; Inno Setup Script for CommonSense
#ifndef AppVersion
#define AppVersion "0.2.0"
#endif

[Setup]
AppId={{COMMONSENSE-DBS-ANALYTICS-2026}}
AppName=CommonSense
AppVersion={#AppVersion}
AppPublisher=CommonSense Team
DefaultDirName={autopf}\CommonSense
DefaultGroupName=CommonSense
OutputDir=dist_installer
OutputBaseFilename=Setup_CommonSense_v{#AppVersion}
#if FileExists("assets\app_icon.ico")
SetupIconFile=assets\app_icon.ico
#endif
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "dist\dbs-json-windows-amd64.exe"; DestDir: "{app}"; Flags: ignoreversion
#if FileExists("assets\app_icon.ico")
Source: "assets\app_icon.ico"; DestDir: "{app}\assets"; Flags: ignoreversion
#endif

[Icons]
#if FileExists("assets\app_icon.ico")
Name: "{group}\CommonSense"; Filename: "{app}\dbs-json-windows-amd64.exe"; IconFilename: "{app}\assets\app_icon.ico"
Name: "{autodesktop}\CommonSense"; Filename: "{app}\dbs-json-windows-amd64.exe"; IconFilename: "{app}\assets\app_icon.ico"; Tasks: desktopicon
#else
Name: "{group}\CommonSense"; Filename: "{app}\dbs-json-windows-amd64.exe"
Name: "{autodesktop}\CommonSense"; Filename: "{app}\dbs-json-windows-amd64.exe"; Tasks: desktopicon
#endif

[Run]
Filename: "{app}\dbs-json-windows-amd64.exe"; Description: "{cm:LaunchProgram,CommonSense}"; Flags: nowait postinstall skipifsilent
