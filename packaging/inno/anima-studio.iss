#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

#ifndef SourceDir
  #define SourceDir "..\..\dist\stage"
#endif

#ifndef OutputDir
  #define OutputDir "..\..\dist"
#endif

#ifndef OutputBaseFilename
  #define OutputBaseFilename "AnimaStudio-" + AppVersion + "-windows-x86_64-setup"
#endif

[Setup]
AppId={{8E9B3F1A-6C4D-4F7A-9E2B-1C3D5E7F9A0B}}
AppName=Anima Studio
AppVersion={#AppVersion}
AppPublisher=Anima Studio
AppPublisherURL=https://github.com/zkz098/anima-studio
AppSupportURL=https://github.com/zkz098/anima-studio/issues
AppUpdatesURL=https://github.com/zkz098/anima-studio/releases
DefaultDirName={autopf}\Anima Studio
DefaultGroupName=Anima Studio
AllowNoIcons=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
CloseApplications=force
CloseApplicationsFilter=anima-desktop.exe
RestartApplications=yes
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
OutputDir={#OutputDir}
OutputBaseFilename={#OutputBaseFilename}
UninstallDisplayIcon={app}\anima-desktop.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#SourceDir}\anima-desktop.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\*.dll"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\Anima Studio"; Filename: "{app}\anima-desktop.exe"
Name: "{autodesktop}\Anima Studio"; Filename: "{app}\anima-desktop.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\anima-desktop.exe"; Description: "{cm:LaunchProgram,Anima Studio}"; Flags: nowait postinstall skipifsilent

; User model weights live in %LOCALAPPDATA%\anima-studio\models (or ANIMA_MODELS_DIR)
; and are intentionally never deleted during upgrades or uninstallation.
