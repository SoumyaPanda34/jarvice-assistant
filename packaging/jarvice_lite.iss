; Jarvice Lite per-user installer (Inno Setup 6). No admin rights needed.
; Build:  .\.venv-lite\Scripts\python.exe scripts\build_lite.py --installer
;   or:   ISCC.exe /DAppVersion=0.1.0 /DSourceDir=..\dist\Jarvice /DOutputDir=..\dist packaging\jarvice_lite.iss
; Installs to %LOCALAPPDATA%\Programs\Jarvice. User data lives in %LOCALAPPDATA%\Jarvice
; (forced by jarvice_installed.marker next to Jarvice.exe); the uninstaller asks before removing it.

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\Jarvice"
#endif
#ifndef OutputDir
  #define OutputDir "..\dist"
#endif

[Setup]
AppId={{6F0C9B1E-4D7A-4E59-9B7C-3A2D5E8F1C40}
AppName=Jarvice Lite
AppVersion={#AppVersion}
AppVerName=Jarvice Lite {#AppVersion}
AppPublisher=Jarvice
DefaultDirName={localappdata}\Programs\Jarvice
DefaultGroupName=Jarvice
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir={#OutputDir}
OutputBaseFilename=Jarvice-Lite-Setup-v{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\Jarvice.exe
UninstallDisplayName=Jarvice Lite
CloseApplications=yes
SetupLogging=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked
Name: "autostart"; Description: "Start Jarvice when I sign in (tray icon, no console)"; GroupDescription: "Startup:"; Flags: unchecked

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "user_data,user_data\*,logs,data,*.bak,user_config.yaml"

[INI]
; Marker that tells Jarvice it is an installed copy -> keep user data in %LOCALAPPDATA%\Jarvice.
Filename: "{app}\jarvice_installed.marker"; Section: "Jarvice"; Key: "installed_by"; String: "Jarvice Lite setup {#AppVersion}"

[Icons]
Name: "{group}\Jarvice"; Filename: "{app}\JarviceTray.exe"; WorkingDir: "{app}"
Name: "{group}\Jarvice (console)"; Filename: "{app}\Jarvice.exe"; WorkingDir: "{app}"
Name: "{group}\Jarvice setup (re-run)"; Filename: "{app}\Jarvice.exe"; Parameters: "--setup"; WorkingDir: "{app}"
Name: "{group}\Jarvice model self-test"; Filename: "{cmd}"; Parameters: "/k ""{app}\Jarvice.exe"" --check-models"; WorkingDir: "{app}"
Name: "{group}\Jarvice README"; Filename: "{app}\README_LITE.txt"
Name: "{group}\Uninstall Jarvice"; Filename: "{uninstallexe}"
Name: "{userdesktop}\Jarvice"; Filename: "{app}\JarviceTray.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Registry]
; Optional "Start Jarvice when I sign in" (per user, no admin). The uninstaller always removes the value.
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "Jarvice"; ValueData: """{app}\JarviceTray.exe"" --background"; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\Jarvice.exe"; Description: "Start Jarvice now (opens first-run setup)"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: files; Name: "{app}\jarvice_installed.marker"
Type: filesandordirs; Name: "{app}\user_data"

[Code]
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  DataDir: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    DataDir := ExpandConstant('{localappdata}\Jarvice');
    if DirExists(DataDir) then
    begin
      if UninstallSilent then
        Exit;
      if MsgBox('Also delete your Jarvice settings and data?' + #13#10 + #13#10 + DataDir + #13#10 + #13#10 +
                '(settings, Spotify login, reminders, app index and logs)' + #13#10 +
                'Choose No to keep them for a later reinstall.',
                mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
        DelTree(DataDir, True, True, True);
    end;
  end;
end;
