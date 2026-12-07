"""Base sécurisée (SQLite) : données chiffrées AES-GCM, enregistrements signés Ed25519, manifeste signé,
journal d'audit chaîné, comptes et rôles. Les clés ne sont accessibles qu'aux comptes Fondateur et Co-fondateur."""
from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..balance import Balance
from ..net.cluster import ClusterConfig
from ..signature import Decision, Profile, Rules
from . import crypto
from .crypto import AuthError, Keys, TamperError
from .rbac import ROLE_PERMISSIONS, Permission, PermissionDenied, Role

SCHEMA = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE accounts(username TEXT PRIMARY KEY, role TEXT NOT NULL, active INTEGER NOT NULL, pwd TEXT NOT NULL,
  wrapped TEXT NOT NULL, must_change INTEGER NOT NULL, created_by TEXT NOT NULL, rev INTEGER NOT NULL, sig TEXT NOT NULL);
CREATE TABLE records(kind TEXT NOT NULL, id TEXT NOT NULL, rev INTEGER NOT NULL, nonce TEXT NOT NULL,
  ct TEXT NOT NULL, sig TEXT NOT NULL, PRIMARY KEY(kind, id));
CREATE TABLE audit(seq INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL,
  detail TEXT NOT NULL, prev TEXT NOT NULL, hash TEXT NOT NULL, sig TEXT NOT NULL);
CREATE TABLE manifest(id INTEGER PRIMARY KEY CHECK(id = 1), counter INTEGER NOT NULL, digest TEXT NOT NULL, sig TEXT NOT NULL);
CREATE TABLE login_failures(username TEXT PRIMARY KEY, count INTEGER NOT NULL, last REAL NOT NULL);
"""
ACCOUNT_FIELDS = ("username", "role", "active", "pwd", "wrapped", "must_change", "created_by", "rev")
GENESIS = "0" * 64
MAX_FAILURES, LOCK_SECONDS = 5, 60


@dataclass
class Session:
    username: str
    role: Role
    keys: Keys | None  # None pour le Développeur : aucun accès cryptographique à la production
    must_change: bool = False  # mot de passe initial à changer avant toute autre opération


def _check_password_policy(password: str) -> None:
    if len(password) < 8 or password.lower() == "admin":
        raise ValueError("Mot de passe : 8 caractères minimum, différent de « admin ».")


class SecureDB:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.anchor_path = self.path.with_suffix(".anchor")
        if not self.path.exists() or not self.anchor_path.exists():
            raise TamperError("Base ou ancre de confiance absente.")
        self.conn = sqlite3.connect(self.path, check_same_thread=False)  # accès sérialisé par le service réseau
        self.conn.row_factory = sqlite3.Row
        self.pub = bytes.fromhex(self._meta("pub"))
        anchor = json.loads(self.anchor_path.read_text(encoding="utf-8"))
        if crypto.sha256(self.pub) != anchor["fingerprint"]:
            raise TamperError("La clé publique de la base ne correspond pas à l'ancre de confiance.")
        self._dummy: str | None = None

    # ---------- création ----------
    @classmethod
    def initialize(cls, path: str | Path) -> "SecureDB":
        """Crée la base avec le compte Fondateur initial admin / admin (changement imposé à la 1re connexion)."""
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        keys = Keys.generate()
        conn = sqlite3.connect(path)
        conn.executescript(SCHEMA)
        conn.execute("INSERT INTO meta VALUES('pub', ?)", (keys.public().hex(),))
        conn.commit()
        conn.close()
        path.with_suffix(".anchor").write_text(json.dumps({"fingerprint": crypto.sha256(keys.public()), "genesis": ""}))
        db = cls(path)
        with db.conn:
            db._save_account(keys, dict(username="admin", role=Role.FOUNDER.value, active=1, pwd=crypto.hash_password("admin"),
                                        wrapped=crypto.wrap(keys.pack(), "admin"), must_change=1, created_by="système", rev=1))
            genesis = db._audit("système", "initialisation", f"pub={keys.public().hex()}", keys)
            db._commit_manifest(keys)
        db._write_anchor(genesis)
        return db

    def _write_anchor(self, genesis: str | None = None) -> None:
        old = json.loads(self.anchor_path.read_text(encoding="utf-8"))
        self.anchor_path.write_text(json.dumps({"fingerprint": crypto.sha256(self.pub),
                                                "genesis": genesis if genesis is not None else old["genesis"]}))

    # ---------- primitives internes ----------
    def _meta(self, key: str) -> str:
        return self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()[0]

    def _account(self, username: str):
        return self.conn.execute("SELECT * FROM accounts WHERE username=?", (username,)).fetchone()

    @staticmethod
    def _account_bytes(row) -> bytes:
        return crypto.canonical({k: row[k] for k in ACCOUNT_FIELDS})

    def _save_account(self, keys: Keys, fields: dict, old_username: str | None = None) -> None:
        sig = crypto.sign(keys.signing, crypto.canonical(fields))
        if old_username:
            self.conn.execute("DELETE FROM accounts WHERE username=?", (old_username,))
        self.conn.execute("INSERT OR REPLACE INTO accounts VALUES(?,?,?,?,?,?,?,?,?)",
                          (*(fields[k] for k in ACCOUNT_FIELDS), sig))

    @staticmethod
    def _record_bytes(kind: str, rid: str, rev: int, nonce: str, ct: str) -> bytes:
        return crypto.canonical({"kind": kind, "id": rid, "rev": rev, "nonce": nonce, "ct": crypto.sha256(bytes.fromhex(ct))})

    def _store_record(self, keys: Keys, kind: str, rid: str, payload: dict) -> None:
        row = self.conn.execute("SELECT rev FROM records WHERE kind=? AND id=?", (kind, rid)).fetchone()
        rev = (row[0] if row else 0) + 1
        nonce, ct = crypto.encrypt(keys.dek, crypto.canonical(payload), f"{kind}:{rid}:{rev}".encode())
        sig = crypto.sign(keys.signing, self._record_bytes(kind, rid, rev, nonce, ct))
        self.conn.execute("INSERT OR REPLACE INTO records VALUES(?,?,?,?,?,?)", (kind, rid, rev, nonce, ct, sig))

    def _read_record(self, keys: Keys, kind: str, rid: str) -> dict | None:
        r = self.conn.execute("SELECT * FROM records WHERE kind=? AND id=?", (kind, rid)).fetchone()
        if r is None:
            return None
        if not crypto.verify(self.pub, r["sig"], self._record_bytes(kind, rid, r["rev"], r["nonce"], r["ct"])):
            raise TamperError(f"Signature invalide : {kind}:{rid}")
        return json.loads(crypto.decrypt(keys.dek, r["nonce"], r["ct"], f"{kind}:{rid}:{r['rev']}".encode()))

    def _digest(self) -> str:
        lines = [f"account:{r['username']}:{r['rev']}:{crypto.sha256(self._account_bytes(r))}"
                 for r in self.conn.execute("SELECT * FROM accounts")]
        lines += [f"{r['kind']}:{r['id']}:{r['rev']}:{crypto.sha256(bytes.fromhex(r['ct']))}"
                  for r in self.conn.execute("SELECT * FROM records")]
        return crypto.sha256("\n".join(sorted(lines)).encode())

    def _commit_manifest(self, keys: Keys) -> None:
        row = self.conn.execute("SELECT counter FROM manifest").fetchone()
        counter, digest = (row[0] if row else 0) + 1, self._digest()
        sig = crypto.sign(keys.signing, crypto.canonical({"counter": counter, "digest": digest}))
        self.conn.execute("INSERT OR REPLACE INTO manifest VALUES(1,?,?,?)", (counter, digest, sig))

    def _audit(self, actor: str, action: str, detail: str = "", keys: Keys | None = None) -> str:
        last = self.conn.execute("SELECT hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
        prev = last[0] if last else GENESIS
        ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        h = crypto.sha256(f"{prev}|{ts}|{actor}|{action}|{detail}".encode())
        sig = crypto.sign(keys.signing, h.encode()) if keys else ""
        self.conn.execute("INSERT INTO audit(ts,actor,action,detail,prev,hash,sig) VALUES(?,?,?,?,?,?,?)",
                          (ts, actor, action, detail, prev, h, sig))
        return h

    # ---------- intégrité ----------
    def verify_integrity(self, deep: bool = False) -> list[str]:
        """Liste des anomalies (vide si la base est intègre). deep=True vérifie aussi tout le journal d'audit."""
        problems = []
        for r in self.conn.execute("SELECT * FROM accounts"):
            if not crypto.verify(self.pub, r["sig"], self._account_bytes(r)):
                problems.append(f"compte « {r['username']} » modifié ou forgé")
        for r in self.conn.execute("SELECT * FROM records"):
            if not crypto.verify(self.pub, r["sig"], self._record_bytes(r["kind"], r["id"], r["rev"], r["nonce"], r["ct"])):
                problems.append(f"enregistrement {r['kind']}:{r['id']} modifié ou forgé")
        m = self.conn.execute("SELECT * FROM manifest").fetchone()
        if m is None or not crypto.verify(self.pub, m["sig"], crypto.canonical({"counter": m["counter"], "digest": m["digest"]})):
            problems.append("manifeste invalide")
        elif m["digest"] != self._digest():
            problems.append("ensemble des enregistrements modifié (ajout, suppression ou retour en arrière)")
        return problems + (self._verify_audit() if deep else [])

    def _verify_audit(self) -> list[str]:
        problems, prev, cur = [], GENESIS, None
        anchor = json.loads(self.anchor_path.read_text(encoding="utf-8"))
        for i, e in enumerate(self.conn.execute("SELECT * FROM audit ORDER BY seq")):
            if e["prev"] != prev:
                problems.append(f"journal : chaîne rompue avant l'entrée {e['seq']}")
            h = crypto.sha256(f"{e['prev']}|{e['ts']}|{e['actor']}|{e['action']}|{e['detail']}".encode())
            if h != e["hash"]:
                problems.append(f"journal : entrée {e['seq']} modifiée")
            if i == 0 and e["hash"] != anchor["genesis"]:
                problems.append("journal : première entrée différente de l'ancre de confiance")
            if e["action"] in ("initialisation", "rotation des clés") and e["detail"].startswith("pub="):
                if e["sig"] and cur is not None and not crypto.verify(cur, e["sig"], e["hash"].encode()):
                    problems.append(f"journal : signature invalide, entrée {e['seq']}")
                cur = bytes.fromhex(e["detail"][4:])
            elif e["sig"] and (cur is None or not crypto.verify(cur, e["sig"], e["hash"].encode())):
                problems.append(f"journal : signature invalide, entrée {e['seq']}")
            prev = e["hash"]
        if cur != self.pub:
            problems.append("journal : la chaîne de clés n'aboutit pas à la clé de confiance")
        return problems

    # ---------- authentification ----------
    def _check_lock(self, username: str) -> None:
        r = self.conn.execute("SELECT * FROM login_failures WHERE username=?", (username,)).fetchone()
        if r and r["count"] >= MAX_FAILURES and time.time() - r["last"] < LOCK_SECONDS:
            raise AuthError(f"Compte verrouillé {LOCK_SECONDS} s après {MAX_FAILURES} échecs.")

    def _fail(self, username: str) -> None:
        r = self.conn.execute("SELECT * FROM login_failures WHERE username=?", (username,)).fetchone()
        count = 1 if (r is None or time.time() - r["last"] >= LOCK_SECONDS) else r["count"] + 1
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO login_failures VALUES(?,?,?)", (username, count, time.time()))
            self._audit(username, "échec de connexion", f"échecs consécutifs : {count}")

    def login(self, username: str, password: str) -> Session:
        self._check_lock(username)
        problems = self.verify_integrity()
        if problems:
            with self.conn:
                self._audit(username, "intégrité compromise", problems[0])
            raise TamperError("Base falsifiée : " + " ; ".join(problems))
        row = self._account(username)
        if self._dummy is None:
            self._dummy = crypto.hash_password("inconnu")
        ok = crypto.check_password(password, row["pwd"] if row else self._dummy)  # même coût si le compte n'existe pas
        if row is None or not row["active"] or not ok:
            self._fail(username)
            raise AuthError("Identifiants invalides.")
        role, keys = Role(row["role"]), None
        if role != Role.DEVELOPER:
            if not row["wrapped"]:
                raise AuthError("Clés à réémettre : demander au Fondateur de redéfinir ce mot de passe.")
            keys = Keys.unpack(crypto.unwrap(row["wrapped"], password))
        with self.conn:
            self.conn.execute("DELETE FROM login_failures WHERE username=?", (username,))
            self._audit(username, "connexion", role.value, keys)
        return Session(username, role, keys, bool(row["must_change"]))

    def _current(self, s: Session):
        row = self._account(s.username)
        if (row is None or not row["active"] or row["role"] != s.role.value
                or not crypto.verify(self.pub, row["sig"], self._account_bytes(row))):
            raise PermissionDenied("Session invalide ou compte révoqué.")
        if s.keys is not None and s.keys.public() != self.pub:
            raise PermissionDenied("Session expirée : les clés ont été renouvelées.")
        return row

    def _guard(self) -> None:
        """Toute opération est refusée tant que la base est altérée (comptes, enregistrements, manifeste)."""
        problems = self.verify_integrity()
        if problems:
            with self.conn:
                self._audit("système", "intégrité compromise", problems[0])
            raise TamperError("Base falsifiée : " + " ; ".join(problems))

    def _need(self, s: Session, perm: Permission) -> None:
        self._guard()
        if self._current(s)["must_change"]:
            raise PermissionDenied("Changement de mot de passe obligatoire.")
        if perm not in ROLE_PERMISSIONS[s.role]:
            with self.conn:
                self._audit(s.username, "accès refusé", perm.value, s.keys)
            raise PermissionDenied(f"Droit manquant : {perm.value}.")

    # ---------- comptes ----------
    def _fields(self, row, **changes) -> dict:
        f = {k: row[k] for k in ACCOUNT_FIELDS}
        f.update(changes)
        f["rev"] = row["rev"] + 1
        return f

    def change_own_password(self, s: Session, old: str, new: str) -> None:
        """Fondateur / Co-fondateur. Au premier changement du Fondateur initial, les clés sont régénérées :
        le mot de passe par défaut ne protège donc plus rien."""
        self._guard()
        row = self._current(s)
        if s.keys is None:
            raise PermissionDenied("Mot de passe assigné par le Fondateur.")
        if not crypto.check_password(old, row["pwd"]):
            raise AuthError("Mot de passe actuel incorrect.")
        _check_password_policy(new)
        if row["must_change"] and s.role == Role.FOUNDER:
            s.keys = self._rotate(s, new, f"premier changement de mot de passe de {s.username}")
            s.must_change = False
            return
        with self.conn:
            self._save_account(s.keys, self._fields(row, pwd=crypto.hash_password(new), wrapped=crypto.wrap(s.keys.pack(), new),
                                                    must_change=0))
            self._audit(s.username, "changement de mot de passe", "", s.keys)
            self._commit_manifest(s.keys)
        s.must_change = False

    def create_account(self, s: Session, username: str, password: str, role: Role) -> None:
        self._need(s, Permission.MANAGE_STAFF)
        if role not in (Role.COFOUNDER, Role.DEVELOPER):
            raise ValueError("Seuls des Co-fondateurs et des Développeurs peuvent être créés.")
        _check_password_policy(password)
        if not username.strip() or len(username) > 64 or self._account(username):
            raise ValueError("Nom vide, trop long ou déjà utilisé.")
        with self.conn:
            wrapped = crypto.wrap(s.keys.pack(), password) if role == Role.COFOUNDER else ""
            self._save_account(s.keys, dict(username=username, role=role.value, active=1, pwd=crypto.hash_password(password),
                                            wrapped=wrapped, must_change=0, created_by=s.username, rev=1))
            self._audit(s.username, "création de compte", f"{username} ({role.value})", s.keys)
            self._commit_manifest(s.keys)

    def revoke_account(self, s: Session, username: str) -> None:
        self._need(s, Permission.MANAGE_STAFF)
        row = self._account(username)
        if row is None or row["role"] == Role.FOUNDER.value:
            raise ValueError("Compte introuvable ou Fondateur (non révocable).")
        with self.conn:
            self._save_account(s.keys, self._fields(row, active=0))
            self._audit(s.username, "révocation de compte", username, s.keys)
            self._commit_manifest(s.keys)

    def set_credentials(self, s: Session, username: str, new_username: str | None = None,
                        new_password: str | None = None) -> None:
        """Fondateur : modifie le nom et/ou le mot de passe d'un compte (le sien, un Co-fondateur ou un Développeur).
        Réémet aussi les clés d'un Co-fondateur après un renouvellement."""
        self._need(s, Permission.MANAGE_STAFF)
        row = self._account(username)
        if row is None:
            raise ValueError("Compte introuvable.")
        changes = {}
        if new_username is not None:
            if not new_username.strip() or len(new_username) > 64 or (new_username != username and self._account(new_username)):
                raise ValueError("Nom vide, trop long ou déjà utilisé.")
            changes["username"] = new_username
        if new_password is not None:
            _check_password_policy(new_password)
            changes["pwd"] = crypto.hash_password(new_password)
            if row["role"] != Role.DEVELOPER.value:
                changes["wrapped"] = crypto.wrap(s.keys.pack(), new_password)
        with self.conn:
            self._save_account(s.keys, self._fields(row, **changes), old_username=username if "username" in changes and new_username != username else None)
            self._audit(s.username, "modification d'identifiants", f"{username} -> {new_username or username}", s.keys)
            self._commit_manifest(s.keys)
        if username == s.username and new_username:
            s.username = new_username

    def list_accounts(self, s: Session) -> list[tuple[str, str, bool, bool]]:
        self._need(s, Permission.AUDIT_READ)
        return [(r["username"], r["role"], bool(r["active"]), bool(r["wrapped"]))
                for r in self.conn.execute("SELECT * FROM accounts ORDER BY CASE role WHEN 'fondateur' THEN 0 WHEN 'co-fondateur' THEN 1 ELSE 2 END, username")]

    # ---------- clés ----------
    def rotate_keys(self, s: Session, password: str) -> None:
        """Fondateur : nouvelles clés de signature et de chiffrement. Les données sont rechiffrées et resignées ;
        les Co-fondateurs doivent voir leur mot de passe redéfini par le Fondateur pour retrouver l'accès aux clés."""
        row = self._current(s)
        self._need(s, Permission.KEYS)
        if not crypto.check_password(password, row["pwd"]):
            raise AuthError("Mot de passe incorrect.")
        s.keys = self._rotate(s, password, "renouvellement demandé")

    def _rotate(self, s: Session, password: str, reason: str) -> Keys:
        old, new = s.keys, Keys.generate()
        with self.conn:
            for r in list(self.conn.execute("SELECT kind, id FROM records")):
                self._store_record(new, r["kind"], r["id"], self._read_record(old, r["kind"], r["id"]))
            for a in list(self.conn.execute("SELECT * FROM accounts")):
                mine = a["username"] == s.username
                self._save_account(new, self._fields(a, wrapped=crypto.wrap(new.pack(), password) if mine else "",
                                                     pwd=crypto.hash_password(password) if mine else a["pwd"],
                                                     must_change=0 if mine else a["must_change"]))
            self._audit(s.username, "rotation des clés", f"pub={new.public().hex()}", old)  # signée par l'ancienne clé
            self.conn.execute("UPDATE meta SET value=? WHERE key='pub'", (new.public().hex(),))
            self._audit(s.username, "clés renouvelées", reason, new)
            self.pub = new.public()
            self._commit_manifest(new)
        self._write_anchor()
        return new

    # ---------- profils et réglages ----------
    def enrol_profile(self, s: Session, profile: Profile) -> None:
        self._need(s, Permission.ENROL)
        with self.conn:
            self._store_record(s.keys, "profile", profile.user_id, {"mean": profile.mean, "std": profile.std, "active": True})
            self._audit(s.username, "enrôlement", profile.user_id, s.keys)
            self._commit_manifest(s.keys)

    def set_profile_active(self, s: Session, user_id: str, active: bool) -> None:
        self._need(s, Permission.ENROL)
        payload = self._read_record(s.keys, "profile", user_id)
        if payload is None:
            raise KeyError(user_id)
        with self.conn:
            self._store_record(s.keys, "profile", user_id, {**payload, "active": active})
            self._audit(s.username, "activation de profil" if active else "désactivation de profil", user_id, s.keys)
            self._commit_manifest(s.keys)

    def delete_profile(self, s: Session, user_id: str) -> None:
        self._need(s, Permission.ENROL)
        with self.conn:
            self.conn.execute("DELETE FROM records WHERE kind='profile' AND id=?", (user_id,))
            self._audit(s.username, "suppression de profil", user_id, s.keys)
            self._commit_manifest(s.keys)

    def list_profiles(self, s: Session) -> list[tuple[str, bool]]:
        """Tous les profils (identifiant, actif) pour l'administration."""
        self._need(s, Permission.ENROL)
        return [(r["id"], bool(self._read_record(s.keys, "profile", r["id"])["active"]))
                for r in list(self.conn.execute("SELECT id FROM records WHERE kind='profile' ORDER BY id"))]

    def load_profiles(self, s: Session) -> list[Profile]:
        self._need(s, Permission.VALIDATE_PASSAGE)
        out = []
        for r in list(self.conn.execute("SELECT id FROM records WHERE kind='profile' ORDER BY id")):
            p = self._read_record(s.keys, "profile", r["id"])
            if p["active"]:
                out.append(Profile(r["id"], p["mean"], p["std"]))
        return out

    def set_balance(self, s: Session, balance: Balance) -> None:
        self._need(s, Permission.CALIBRATE)
        with self.conn:
            self._store_record(s.keys, "setting", "balance", {"gain": balance.gain, "offset": balance.offset})
            self._audit(s.username, "balance validée", f"{len(balance.offset)} mesures", s.keys)
            self._commit_manifest(s.keys)

    def get_balance(self, s: Session) -> Balance | None:
        self._need(s, Permission.VALIDATE_PASSAGE)
        p = self._read_record(s.keys, "setting", "balance")
        return Balance(p["gain"], p["offset"]) if p else None

    def set_rules(self, s: Session, rules: Rules) -> None:
        self._need(s, Permission.CALIBRATE)
        with self.conn:
            self._store_record(s.keys, "setting", "rules", {"k": rules.k})
            self._audit(s.username, "seuils de tolérance modifiés", f"k={rules.k}", s.keys)
            self._commit_manifest(s.keys)

    def get_rules(self, s: Session) -> Rules:
        self._need(s, Permission.VALIDATE_PASSAGE)
        p = self._read_record(s.keys, "setting", "rules")
        return Rules(**p) if p else Rules()

    # ---------- architecture et sessions officielles ----------
    def set_cluster(self, s: Session, cluster: ClusterConfig) -> None:
        self._need(s, Permission.MANAGE_CLUSTER)
        with self.conn:
            self._store_record(s.keys, "setting", "cluster", cluster.to_dict())
            self._audit(s.username, "architecture Groupée modifiée", ", ".join(f"{r}={m.host}:{m.port}" for r, m in cluster.machines.items()), s.keys)
            self._commit_manifest(s.keys)

    def get_cluster(self, s: Session) -> ClusterConfig | None:
        self._need(s, Permission.VALIDATE_PASSAGE)
        p = self._read_record(s.keys, "setting", "cluster")
        return ClusterConfig.from_dict(p) if p else None

    def _set_session(self, s: Session, active: bool) -> None:
        self._need(s, Permission.MANAGE_CLUSTER)
        with self.conn:
            self._store_record(s.keys, "setting", "session", {"active": active, "by": s.username})
            self._audit(s.username, "session officielle démarrée" if active else "session officielle arrêtée", "", s.keys)
            self._commit_manifest(s.keys)

    def start_session(self, s: Session) -> None:
        self._set_session(s, True)

    def stop_session(self, s: Session) -> None:
        self._set_session(s, False)

    # ---------- journal ----------
    def log_passage(self, s: Session, decision: Decision, note: str = "") -> None:
        """Inscrit un passage réel au journal ; exige une session officielle active."""
        self._need(s, Permission.VALIDATE_PASSAGE)
        session = self._read_record(s.keys, "setting", "session")
        if not (session and session["active"]):
            raise PermissionDenied("Aucune session officielle active : lancer la session avant de valider des passages.")
        info = {"resultat": "vert" if decision.green else "rouge", "profil": decision.user_id,
                "plus_proche": decision.nearest, "rms": round(decision.rms, 3) if math.isfinite(decision.rms) else None}
        if note:
            info["note"] = note
        detail = crypto.canonical(info).decode()
        with self.conn:
            self._audit(s.username, "passage", detail, s.keys)

    def read_audit(self, s: Session, limit: int = 50) -> list[dict]:
        self._need(s, Permission.AUDIT_READ)
        rows = self.conn.execute("SELECT * FROM audit ORDER BY seq DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in reversed(rows)]
