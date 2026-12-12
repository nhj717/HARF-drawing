; Inno Setup 6 script for the HARF-Drawing Windows installer.
;
; Build from the repository root (icons and the PyInstaller dist must
; already exist):
;
;     ISCC.exe packaging\windows\installer.iss
;
; The version defaults to 1.0.0 and can be overridden on the command
; line, e.g.:
;
;     ISCC.exe /DMyAppVersion=1.2.3 packaging\windows\installer.iss
;
; Output: artifacts\HARF-Drawing-Setup-<version>-win64.exe

#ifndef MyAppVersion
#define MyAppVersion "1.0.0"
#endif

#define MyAppName "HARF-Drawing"
#define MyAppPublisher "nhj717"
#define MyAppURL "https://github.com/nhj717/HARF-drawing"
#define MyAppExeName "HARF-Drawing.exe"

[Setup]
; Fixed GUID: upgrades/uninstalls stay tied to this app identity.
AppId={{4E9C6A1F-8B3D-4F72-9C5A-2D7E1B0A3F64}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
; Per-user install by default (no admin rights needed); an elevated
; all-users install is still offered via the dialog.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
OutputDir=..\..\artifacts
OutputBaseFilename=HARF-Drawing-Setup-{#MyAppVersion}-win64
SetupIconFile=..\build\harf_drawing.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma
SolidCompression=yes
; Refresh Windows Explorer's icon cache on upgrade so a changed
; executable icon shows up immediately instead of after a reboot.
ChangesAssociations=yes
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
; Desktop icon enabled by default (omit the 'unchecked' flag).
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\..\dist\HARF-Drawing\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
; IconFilename pins the shortcut icon to the executable so the new logo
; is displayed even if the shell icon cache is stale.
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
; 'skipifsilent' removed: /SILENT in-place upgrades must also relaunch
; the app (Inno's /RESTARTAPPLICATIONS closes it during the upgrade).
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#MyAppName}}"; Flags: nowait postinstall
