; Installeur Windows (Inno Setup 6) : iscc /DAppVersion=0.7.1 installer\installer.iss
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
; Même AppId à chaque version : une nouvelle version s'installe par-dessus l'ancienne.
AppId={{6F1C2B8E-4D0A-4E57-9B35-7A3E2C91D4F0}
AppName=NexusStep
AppVersion={#AppVersion}
AppVerName=NexusStep {#AppVersion}
AppPublisher=NexusStep
DefaultDirName={autopf}\NexusStep
DefaultGroupName=NexusStep
OutputDir=..\dist
OutputBaseFilename=NexusStep-Setup-{#AppVersion}
SetupIconFile=nexusstep.ico
UninstallDisplayIcon={app}\NexusStep.exe
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern

[Languages]
Name: "french"; MessagesFile: "compiler:Languages\French.isl"

[Tasks]
Name: "desktopicon"; Description: "Créer une icône sur le bureau"; Flags: unchecked

[Files]
Source: "..\dist\NexusStep\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\NexusStep"; Filename: "{app}\NexusStep.exe"
Name: "{autodesktop}\NexusStep"; Filename: "{app}\NexusStep.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\NexusStep.exe"; Description: "Lancer NexusStep"; Flags: nowait postinstall skipifsilent

; Les données (configuration, base chiffrée, calibration, journal) vivent dans %APPDATA%\NexusStep :
; elles ne sont ni modifiées par une mise à jour ni supprimées par la désinstallation.
