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

#ifndef CudaVersion
  #define CudaVersion "13.5.1"
#endif

#ifndef CudaRuntimeUrl
  #define CudaRuntimeUrl ""
#endif

#ifndef CudaRuntimeSha256
  #define CudaRuntimeSha256 ""
#endif

#ifndef CudaRequiredDlls
  #define CudaRequiredDlls ""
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
CloseApplicationsFilter=anima-desktop.exe,anima-studio.exe
RestartApplications=yes
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
OutputDir={#OutputDir}
OutputBaseFilename={#OutputBaseFilename}
UninstallDisplayIcon={app}\anima-studio.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#SourceDir}\anima-studio.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\anima-desktop.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\cuda-runtime.json"; DestDir: "{app}"; Flags: ignoreversion

[InstallDelete]
Type: files; Name: "{app}\cudart64_*.dll"
Type: files; Name: "{app}\cublasLt64_*.dll"
Type: files; Name: "{app}\cublas64_*.dll"
Type: files; Name: "{app}\curand64_*.dll"
Type: files; Name: "{app}\nvrtc64_*.dll"
Type: files; Name: "{app}\nvrtc-builtins64_*.dll"
Type: files; Name: "{app}\nvJitLink_*.dll"
Type: files; Name: "{app}\nvfatbin_*.dll"
Type: files; Name: "{app}\install-channel.txt"

[Icons]
Name: "{autoprograms}\Anima Studio"; Filename: "{app}\anima-studio.exe"
Name: "{autodesktop}\Anima Studio"; Filename: "{app}\anima-studio.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\anima-studio.exe"; Description: "{cm:LaunchProgram,Anima Studio}"; Flags: nowait postinstall skipifsilent

[Code]
var
  DownloadPage: TDownloadWizardPage;
  RequiredDllList: array of String;

function GetCudaMajorMinor(const Ver: String): String;
var
  P1, P2: Integer;
  Rest: String;
begin
  Result := '';
  P1 := Pos('.', Ver);
  if P1 <= 1 then
    Exit;
  Rest := Copy(Ver, P1 + 1, Length(Ver) - P1);
  P2 := Pos('.', Rest);
  if P2 > 1 then
    Result := Copy(Ver, 1, P1 - 1) + '.' + Copy(Rest, 1, P2 - 1)
  else if Length(Rest) > 0 then
    Result := Ver;
end;

procedure LoadRequiredDllList();
var
  Raw, Part: String;
  P, Count: Integer;
begin
  Count := 0;
  Raw := Trim('{#CudaRequiredDlls}');
  SetArrayLength(RequiredDllList, 0);
  while Length(Raw) > 0 do
  begin
    P := Pos(';', Raw);
    if P > 0 then
    begin
      Part := Trim(Copy(Raw, 1, P - 1));
      Raw := Copy(Raw, P + 1, Length(Raw) - P);
    end
    else
    begin
      Part := Trim(Raw);
      Raw := '';
    end;
    if Part <> '' then
    begin
      Count := Count + 1;
      SetArrayLength(RequiredDllList, Count);
      RequiredDllList[Count - 1] := Part;
    end;
  end;
end;

function HasAllCudaDllsInDir(const Dir: String): Boolean;
var
  I: Integer;
begin
  Result := False;
  if (Dir = '') or (GetArrayLength(RequiredDllList) = 0) or (not DirExists(Dir)) then
    Exit;
  for I := 0 to GetArrayLength(RequiredDllList) - 1 do
  begin
    if not FileExists(AddBackslash(Dir) + RequiredDllList[I]) then
      Exit;
  end;
  Result := True;
end;

function PathCoversAllCudaDlls(): Boolean;
var
  EnvPath, Dir: String;
  P, I: Integer;
  Found: array of Boolean;
  AllFound: Boolean;
begin
  Result := False;
  if GetArrayLength(RequiredDllList) = 0 then
  begin
    Result := True;
    Exit;
  end;
  SetArrayLength(Found, GetArrayLength(RequiredDllList));
  for I := 0 to GetArrayLength(Found) - 1 do
    Found[I] := False;

  EnvPath := GetEnv('PATH');
  while Length(EnvPath) > 0 do
  begin
    P := Pos(';', EnvPath);
    if P > 0 then
    begin
      Dir := Trim(Copy(EnvPath, 1, P - 1));
      EnvPath := Copy(EnvPath, P + 1, Length(EnvPath) - P);
    end
    else
    begin
      Dir := Trim(EnvPath);
      EnvPath := '';
    end;
    if (Dir <> '') and DirExists(Dir) then
    begin
      AllFound := True;
      for I := 0 to GetArrayLength(RequiredDllList) - 1 do
      begin
        if (not Found[I]) and FileExists(AddBackslash(Dir) + RequiredDllList[I]) then
          Found[I] := True;
        if not Found[I] then
          AllFound := False;
      end;
      if AllFound then
      begin
        Result := True;
        Exit;
      end;
    end;
  end;
end;

function HasCudaRuntimeAvailable(): Boolean;
var
  CacheDir, CudaPath, CudaHome, MajorMinor, StdRoot: String;
begin
  if GetArrayLength(RequiredDllList) = 0 then
  begin
    Result := True;
    Exit;
  end;

  CacheDir := ExpandConstant('{localappdata}\anima-studio\cuda-runtime\{#CudaVersion}');
  if HasAllCudaDllsInDir(CacheDir) then
  begin
    Result := True;
    Exit;
  end;

  CudaPath := GetEnv('CUDA_PATH');
  if HasAllCudaDllsInDir(AddBackslash(CudaPath) + 'bin') or
     HasAllCudaDllsInDir(AddBackslash(CudaPath) + 'bin\x64') then
  begin
    Result := True;
    Exit;
  end;

  CudaHome := GetEnv('CUDA_HOME');
  if HasAllCudaDllsInDir(AddBackslash(CudaHome) + 'bin') or
     HasAllCudaDllsInDir(AddBackslash(CudaHome) + 'bin\x64') then
  begin
    Result := True;
    Exit;
  end;

  MajorMinor := GetCudaMajorMinor('{#CudaVersion}');
  if MajorMinor <> '' then
  begin
    StdRoot := 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v' + MajorMinor;
    if HasAllCudaDllsInDir(AddBackslash(StdRoot) + 'bin') or
       HasAllCudaDllsInDir(AddBackslash(StdRoot) + 'bin\x64') then
    begin
      Result := True;
      Exit;
    end;
  end;

  Result := PathCoversAllCudaDlls();
end;

function EscapePsSingleQuoted(const S: String): String;
begin
  Result := S;
  StringChangeEx(Result, '''', '''''', True);
end;

procedure DownloadAndInstallCudaRuntime();
var
  ZipPath, CacheDir, PsArgs, ActualSha, ExpectedSha: String;
  ResultCode: Integer;
begin
  ZipPath := ExpandConstant('{tmp}\cuda-runtime.zip');
  CacheDir := ExpandConstant('{localappdata}\anima-studio\cuda-runtime\{#CudaVersion}');
  ExpectedSha := Lowercase(Trim('{#CudaRuntimeSha256}'));

  DownloadPage.Clear;
  DownloadPage.Add('{#CudaRuntimeUrl}', 'cuda-runtime.zip', ExpectedSha);
  DownloadPage.Show;
  try
    try
      DownloadPage.Download;

      if ExpectedSha <> '' then
      begin
        ActualSha := Lowercase(GetSHA256OfFile(ZipPath));
        if ActualSha <> ExpectedSha then
        begin
          MsgBox(
            'The downloaded CUDA runtime archive failed integrity verification. ' +
            'Anima Studio will retry downloading it on first launch.',
            mbInformation,
            MB_OK
          );
          Exit;
        end;
      end;

      ForceDirectories(CacheDir);
      PsArgs := '-NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath ''' +
        EscapePsSingleQuoted(ZipPath) + ''' -DestinationPath ''' +
        EscapePsSingleQuoted(CacheDir) + ''' -Force"';
      if (not Exec('powershell.exe', PsArgs, '', SW_HIDE, ewWaitUntilTerminated, ResultCode)) or
         (ResultCode <> 0) then
      begin
        MsgBox(
          'Could not extract CUDA runtime libraries during setup. ' +
          'Anima Studio will automatically retry downloading them on first launch.',
          mbInformation,
          MB_OK
        );
      end;
    except
      MsgBox(
        'Could not download CUDA {#CudaVersion} runtime libraries right now (' +
        AddPeriod(GetExceptionMessage) + '). ' +
        'Anima Studio will automatically retry downloading them on first launch.',
        mbInformation,
        MB_OK
      );
    end;
  finally
    DownloadPage.Hide;
  end;
end;

procedure InitializeWizard();
begin
  LoadRequiredDllList();
  DownloadPage := CreateDownloadPage(
    'CUDA Runtime',
    'Downloading required CUDA {#CudaVersion} runtime libraries...',
    nil
  );
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if (CurPageID = wpReady) and (not WizardSilent()) and ('{#CudaRuntimeUrl}' <> '') then
  begin
    if not HasCudaRuntimeAvailable() then
      DownloadAndInstallCudaRuntime();
  end;
end;

// User model weights live in %LOCALAPPDATA%\anima-studio\models (or ANIMA_MODELS_DIR)
// and CUDA runtime DLLs downloaded on demand live in %LOCALAPPDATA%\anima-studio\cuda-runtime\<ver>.
// Neither directory is deleted during upgrades or uninstallation.
