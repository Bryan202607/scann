"""Opérations d'administration (profils, balance, seuils, comptes, architecture, journal, clés), identiques en
mode Individuel (LocalAdmin, base locale) et Groupé (RemoteAdmin, via la machine 1). Droits contrôlés par la base."""
from __future__ import annotations

from .backends import profile_from_dict, profile_to_dict
from .balance import Balance
from .net.cluster import ClusterConfig
from .net.wire import Client
from .security.rbac import Role
from .security.vault import SecureDB, Session
from .signature import Profile, Rules


class LocalAdmin:
    def __init__(self, db: SecureDB, session: Session) -> None:
        self.db, self.s = db, session

    def list_profiles(self) -> list[tuple[str, bool]]:
        return self.db.list_profiles(self.s)

    def enrol_profile(self, profile: Profile) -> None:
        self.db.enrol_profile(self.s, profile)

    def set_profile_active(self, user_id: str, active: bool) -> None:
        self.db.set_profile_active(self.s, user_id, active)

    def delete_profile(self, user_id: str) -> None:
        self.db.delete_profile(self.s, user_id)

    def get_balance(self) -> Balance | None:
        return self.db.get_balance(self.s)

    def set_balance(self, balance: Balance) -> None:
        self.db.set_balance(self.s, balance)

    def get_rules(self) -> Rules:
        return self.db.get_rules(self.s)

    def set_rules(self, rules: Rules) -> None:
        self.db.set_rules(self.s, rules)

    def list_accounts(self) -> list[tuple[str, str, bool, bool]]:
        return self.db.list_accounts(self.s)

    def create_account(self, username: str, password: str, role: Role) -> None:
        self.db.create_account(self.s, username, password, role)

    def revoke_account(self, username: str) -> None:
        self.db.revoke_account(self.s, username)

    def set_credentials(self, username: str, new_username: str | None = None, new_password: str | None = None) -> None:
        self.db.set_credentials(self.s, username, new_username, new_password)

    def rotate_keys(self, password: str) -> None:
        self.db.rotate_keys(self.s, password)

    def get_cluster(self) -> ClusterConfig | None:
        return self.db.get_cluster(self.s)

    def set_cluster(self, cluster: ClusterConfig) -> None:
        self.db.set_cluster(self.s, cluster)

    def read_audit(self, limit: int = 200) -> list[dict]:
        return self.db.read_audit(self.s, limit)

    def verify_integrity(self, deep: bool = True) -> list[str]:
        return self.db.verify_integrity(deep)


def dispatch(admin: LocalAdmin, method: str, a: dict):
    """Côté machine 1 : liste blanche des opérations appelables à distance, avec conversion JSON."""
    if method == "list_profiles":
        return [list(x) for x in admin.list_profiles()]
    if method == "enrol_profile":
        return admin.enrol_profile(profile_from_dict(a["profile"]))
    if method == "set_profile_active":
        return admin.set_profile_active(a["user_id"], bool(a["active"]))
    if method == "delete_profile":
        return admin.delete_profile(a["user_id"])
    if method == "get_balance":
        b = admin.get_balance()
        return {"gain": b.gain, "offset": b.offset} if b else None
    if method == "set_balance":
        return admin.set_balance(Balance(a["gain"], a["offset"]))
    if method == "get_rules":
        return {"k": admin.get_rules().k}
    if method == "set_rules":
        return admin.set_rules(Rules(k=float(a["k"])))
    if method == "list_accounts":
        return [list(x) for x in admin.list_accounts()]
    if method == "create_account":
        return admin.create_account(a["username"], a["password"], Role(a["role"]))
    if method == "revoke_account":
        return admin.revoke_account(a["username"])
    if method == "set_credentials":
        return admin.set_credentials(a["username"], a.get("new_username"), a.get("new_password"))
    if method == "rotate_keys":
        return admin.rotate_keys(a["password"])
    if method == "get_cluster":
        c = admin.get_cluster()
        return c.to_dict() if c else None
    if method == "set_cluster":
        return admin.set_cluster(ClusterConfig.from_dict(a["cluster"]))
    if method == "read_audit":
        return admin.read_audit(int(a.get("limit", 200)))
    if method == "verify_integrity":
        return admin.verify_integrity(bool(a.get("deep", True)))
    raise ValueError(f"opération d'administration inconnue : {method}")


class RemoteAdmin:
    def __init__(self, client: Client, token: str) -> None:
        self.client, self.token = client, token

    def _call(self, method: str, **args):
        return self.client.call("admin", token=self.token, method=method, args=args)

    def list_profiles(self) -> list[tuple[str, bool]]:
        return [(u, bool(a)) for u, a in self._call("list_profiles")]

    def enrol_profile(self, profile: Profile) -> None:
        self._call("enrol_profile", profile=profile_to_dict(profile))

    def set_profile_active(self, user_id: str, active: bool) -> None:
        self._call("set_profile_active", user_id=user_id, active=active)

    def delete_profile(self, user_id: str) -> None:
        self._call("delete_profile", user_id=user_id)

    def get_balance(self) -> Balance | None:
        d = self._call("get_balance")
        return Balance(d["gain"], d["offset"]) if d else None

    def set_balance(self, balance: Balance) -> None:
        self._call("set_balance", gain=balance.gain, offset=balance.offset)

    def get_rules(self) -> Rules:
        return Rules(**self._call("get_rules"))

    def set_rules(self, rules: Rules) -> None:
        self._call("set_rules", k=rules.k)

    def list_accounts(self) -> list[tuple[str, str, bool, bool]]:
        return [(u, r, bool(a), bool(k)) for u, r, a, k in self._call("list_accounts")]

    def create_account(self, username: str, password: str, role: Role) -> None:
        self._call("create_account", username=username, password=password, role=role.value)

    def revoke_account(self, username: str) -> None:
        self._call("revoke_account", username=username)

    def set_credentials(self, username: str, new_username: str | None = None, new_password: str | None = None) -> None:
        self._call("set_credentials", username=username, new_username=new_username, new_password=new_password)

    def rotate_keys(self, password: str) -> None:
        self._call("rotate_keys", password=password)

    def get_cluster(self) -> ClusterConfig | None:
        d = self._call("get_cluster")
        return ClusterConfig.from_dict(d) if d else None

    def set_cluster(self, cluster: ClusterConfig) -> None:
        self._call("set_cluster", cluster=cluster.to_dict())

    def read_audit(self, limit: int = 200) -> list[dict]:
        return self._call("read_audit", limit=limit)

    def verify_integrity(self, deep: bool = True) -> list[str]:
        return self._call("verify_integrity", deep=deep)
