; SkelaToF setup (Inno Setup 6). Built by make_package.py --setup:
;   ISCC /DSrcDir=<ready folder> /DOutDir=<output folder> /DAppVersion=0.1.0 setup.iss
; Over 2 GB, so the setup comes as an .exe plus .bin parts that must stay in the same folder.
; With /DUpdateOnly=1 (make_package.py --update) it builds a small update setup instead: everything except the Python /
; CUDA / TensorRT runtime, for a PC that already has this runtime (checked by its ID, kjt_runtime_id.txt).
; Running a setup over an existing install updates it in place: the app and engine are stopped first, the engine and
; sensor folders are replaced as a whole (no stale files), and the license, settings and GPU model cache in
; %LOCALAPPDATA%\KJT are kept.

#ifndef SrcDir
  #define SrcDir "..\build\SkelaToF 0.1.0 Beta"
#endif
#ifndef OutDir
  #define OutDir "..\build\Setup"
#endif
#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef RuntimeId
  #define RuntimeId "unknown"
#endif
#define AppName "SkelaToF"
#define MinDriver 570
#define DriverUrl "https://www.nvidia.com/Download/index.aspx"

[Setup]
AppId={{F06638E4-2A46-4EDD-84C3-22D7797B93E7}
AppName={#AppName}
AppVersion={#AppVersion} Beta
AppVerName={#AppName} {#AppVersion} Beta
AppPublisher=SkelaToF
VersionInfoVersion={#AppVersion}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
UsePreviousGroup=no
OutputDir={#OutDir}
#ifdef UpdateOnly
OutputBaseFilename=SkelaToF_{#AppVersion}_Beta_Update
DisableDirPage=yes
#else
OutputBaseFilename=SkelaToF_{#AppVersion}_Beta_Setup
#endif
SetupIconFile={#SrcDir}\Assets\app.ico
UninstallDisplayIcon={app}\SkelaToF.exe
UninstallDisplayName={#AppName} {#AppVersion} Beta
WizardStyle=modern
Compression=lzma2/normal
SolidCompression=no
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=6
#ifdef UpdateOnly
DiskSpanning=no
#else
DiskSpanning=yes
#endif
DiskSliceSize=max
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
MinVersion=10.0.17763
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=dialog commandline
CloseApplications=yes

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"

[Messages]
WelcomeLabel2=This installs [name/ver] on your computer.%n%nEverything the tracker needs is included: the app, the tracking engine, the NVIDIA CUDA and TensorRT runtimes, Python and the sensor library. The next page checks your graphics card and driver.%n%nIt is recommended that you close all other applications before continuing.
FinishedLabel=Setup has finished installing [name] on your computer.%n%nNext: start the app, open the License page, copy this PC's machine ID and import the license file (.kjtlic) issued for it. Tracking starts as soon as the license is imported.%n%nOn the first start with this graphics card the model is prepared for the card once (1 to 3 minutes).

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[InstallDelete]
; replaced as a whole on every install / update, so files removed in a newer version do not linger
Type: filesandordirs; Name: "{app}\engine"
Type: filesandordirs; Name: "{app}\sensor"
; left over from when the app was called KJT Body Tracker
Type: files; Name: "{app}\KJTTracker.*"
Type: filesandordirs; Name: "{autoprograms}\KJT Body Tracker"
Type: files; Name: "{autodesktop}\KJT Body Tracker.lnk"

[Files]
#ifdef UpdateOnly
Source: "{#SrcDir}\*"; DestDir: "{app}"; Excludes: "\runtime\*"; Flags: recursesubdirs createallsubdirs ignoreversion
#else
Source: "{#SrcDir}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
#endif

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\SkelaToF.exe"; WorkingDir: "{app}"
Name: "{group}\Read me"; Filename: "{app}\Read me.txt"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\SkelaToF.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\SkelaToF.exe"; Description: "Start {#AppName}"; Flags: postinstall nowait skipifsilent
Filename: "{app}\Read me.txt"; Description: "Show the read-me"; Flags: postinstall shellexec skipifsilent unchecked

[UninstallDelete]
Type: filesandordirs; Name: "{app}\engine\__pycache__"

[Code]
var
  CheckPage: TOutputMsgMemoWizardPage;
  DriverButton: TNewButton;
  GpuName, GpuMem, GpuCC, DriverVer, OtherGpus: String;
  HasNvidia, DriverOk, CardOk: Boolean;

function Trim2(S: String): String;
begin
  Result := Trim(S);
end;

{ run a command line hidden, return its first output line ('' on failure) }
function RunCapture(const Exe, Params: String): String;
var
  Tmp: String;
  Code: Integer;
  Lines: TArrayOfString;
begin
  Result := '';
  Tmp := ExpandConstant('{tmp}\kjt_check.txt');
  DeleteFile(Tmp);
  if Exec(ExpandConstant('{cmd}'), '/C ""' + Exe + '" ' + Params + ' > "' + Tmp + '" 2>nul"', '', SW_HIDE,
          ewWaitUntilTerminated, Code) and (Code = 0) then
    if LoadStringsFromFile(Tmp, Lines) and (GetArrayLength(Lines) > 0) then
      Result := Trim2(Lines[0]);
end;

function NextField(var S: String): String;
var
  P: Integer;
begin
  P := Pos(',', S);
  if P = 0 then begin
    Result := Trim2(S);
    S := '';
  end else begin
    Result := Trim2(Copy(S, 1, P - 1));
    S := Copy(S, P + 1, Length(S));
  end;
end;

function MajorOf(V: String): Integer;
var
  P: Integer;
begin
  P := Pos('.', V);
  if P > 0 then V := Copy(V, 1, P - 1);
  Result := StrToIntDef(V, 0);
end;

{ compute capability "8.6" -> 86 }
function CCValue(V: String): Integer;
var
  P: Integer;
begin
  P := Pos('.', V);
  if P = 0 then
    Result := StrToIntDef(V, 0) * 10
  else
    Result := StrToIntDef(Copy(V, 1, P - 1), 0) * 10 + StrToIntDef(Copy(V, P + 1, 1), 0);
end;

procedure ListAdapters;
var
  Locator, Svc, Items, Item: Variant;
  I: Integer;
begin
  OtherGpus := '';
  try
    Locator := CreateOleObject('WbemScripting.SWbemLocator');
    Svc := Locator.ConnectServer('.', 'root\CIMV2');
    Items := Svc.ExecQuery('SELECT Name, DriverVersion FROM Win32_VideoController');
    for I := 0 to Items.Count - 1 do begin
      Item := Items.ItemIndex(I);
      if OtherGpus <> '' then OtherGpus := OtherGpus + ', ';
      OtherGpus := OtherGpus + Item.Name;
    end;
  except
    OtherGpus := '(could not list the graphics adapters)';
  end;
end;

procedure DetectGpu;
var
  Smi, S: String;
begin
  HasNvidia := False; DriverOk := False; CardOk := False;
  GpuName := ''; GpuMem := ''; GpuCC := ''; DriverVer := '';
  ListAdapters;
  Smi := ExpandConstant('{sys}\nvidia-smi.exe');
  if not FileExists(Smi) then
    Smi := ExpandConstant('{commonpf64}\NVIDIA Corporation\NVSMI\nvidia-smi.exe');
  if not FileExists(Smi) then Exit;
  S := RunCapture(Smi, '--query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader');
  if S = '' then
    S := RunCapture(Smi, '--query-gpu=name,driver_version,memory.total --format=csv,noheader');
  if S = '' then Exit;
  HasNvidia := True;
  GpuName := NextField(S);
  DriverVer := NextField(S);
  GpuMem := NextField(S);
  GpuCC := NextField(S);
  DriverOk := MajorOf(DriverVer) >= {#MinDriver};
  CardOk := (GpuCC = '') or (CCValue(GpuCC) >= 75);
end;

function CheckText: String;
var
  T, NL: String;
begin
  NL := #13#10;
  T := 'GRAPHICS CARD AND DRIVER (needed to run the tracking model)' + NL;
  if not HasNvidia then begin
    T := T + '  PROBLEM  No NVIDIA graphics card with a working NVIDIA driver was found.' + NL +
             '           Graphics adapters in this PC: ' + OtherGpus + NL +
             '           The tracker needs an NVIDIA GeForce RTX 20 / GTX 16 series or newer card. If this PC has' + NL +
             '           one, install its driver first (button below), then run this setup again.' + NL;
  end else begin
    if CardOk then
      T := T + '  OK       ' + GpuName + ', ' + GpuMem
    else
      T := T + '  PROBLEM  ' + GpuName + ', ' + GpuMem;
    if GpuCC <> '' then T := T + ', compute capability ' + GpuCC;
    if CardOk then T := T + ': supported' + NL
    else T := T + ': too old. The tracker needs an RTX 20 / GTX 16 series (Turing) or newer card.' + NL;
    if DriverOk then
      T := T + '  OK       NVIDIA driver ' + DriverVer + ' (' + IntToStr({#MinDriver}) + ' or newer needed)' + NL
    else
      T := T + '  UPDATE   NVIDIA driver ' + DriverVer + ' is too old: version ' + IntToStr({#MinDriver}) +
               ' or newer is needed. Update it with the button below' + NL +
               '           (or the NVIDIA app / Windows Update), before or after installing.' + NL;
  end;
  T := T + NL + 'INSTALLED WITH THE TRACKER (into its program folder; nothing else on the PC is changed)' + NL +
    '  - NVIDIA CUDA 12.8 runtime: cudart, cuBLAS, cuFFT, cuSOLVER, cuSPARSE, cuRAND, NVRTC' + NL +
    '  - NVIDIA TensorRT 11.5 runtime, with model builders for RTX 20, 30, 40 and 50 series cards' + NL +
    '  - Python 3.11 engine runtime with PyTorch 2.11, NumPy, SciPy and OpenCV' + NL +
    '  - .NET 8 and Windows App SDK 1.8 (built into the app)' + NL +
    '  - Microsoft Visual C++ runtime' + NL +
    '  - Orbbec Femto Bolt sensor library (Orbbec K4A wrapper 2.0.12, with its depth engine)' + NL +
    '  - The tracking model, encrypted: it runs only with a license issued for this PC' + NL +
    NL + 'NOT INCLUDED' + NL +
    '  - The NVIDIA graphics driver. It comes from NVIDIA (or Windows Update) and cannot be bundled.' + NL +
    NL + 'AFTER INSTALLING' + NL +
    '  1. Start the app, open the License page, copy the machine ID and import the license file' + NL +
    '     (.kjtlic) issued for it.' + NL +
    '  2. If this graphics card model differs from the one the model was built on, the first start' + NL +
    '     prepares the model for it once (1 to 3 minutes). Later starts take a few seconds.' + NL +
    NL + 'Disk space: about 7 GB.';
  Result := T;
end;

procedure DriverButtonClick(Sender: TObject);
var
  Code: Integer;
begin
  ShellExec('open', '{#DriverUrl}', '', '', SW_SHOWNORMAL, ewNoWait, Code);
end;

procedure InitializeWizard;
begin
  DetectGpu;
  CheckPage := CreateOutputMsgMemoPage(wpWelcome, 'System check',
    'Your graphics card and driver, and what this installer adds.',
    'The tracker runs its model on an NVIDIA graphics card. Everything else it needs is included below.',
    CheckText);
  DriverButton := TNewButton.Create(CheckPage);
  DriverButton.Parent := CheckPage.Surface;
  DriverButton.Caption := 'Get the NVIDIA driver...';
  DriverButton.Width := ScaleX(170);
  DriverButton.Height := ScaleY(25);
  DriverButton.Left := 0;
  DriverButton.OnClick := @DriverButtonClick;
  DriverButton.Visible := (not HasNvidia) or (not DriverOk);
  if DriverButton.Visible then begin  { make room under the text for the button }
    CheckPage.RichEditViewer.Height := CheckPage.RichEditViewer.Height - DriverButton.Height - ScaleY(8);
    DriverButton.Top := CheckPage.RichEditViewer.Top + CheckPage.RichEditViewer.Height + ScaleY(8);
  end;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if (CurPageID = CheckPage.ID) and ((not HasNvidia) or (not CardOk)) then
    Result := MsgBox('No supported NVIDIA graphics card was found, so the tracker will not be able to track people on' +
      ' this PC (the app still opens).' + #13#10#13#10 + 'Install anyway?', mbConfirmation, MB_YESNO) = IDYES
  else if (CurPageID = CheckPage.ID) and (not DriverOk) then
    MsgBox('The NVIDIA driver needs updating to version {#MinDriver} or newer before tracking will work. ' +
      'You can do that after installing.', mbInformation, MB_OK);
end;

function UpdateReadyMemo(Space, NewLine, MemoUserInfoInfo, MemoDirInfo, MemoTypeInfo, MemoComponentsInfo,
  MemoGroupInfo, MemoTasksInfo: String): String;
var
  G: String;
begin
  if HasNvidia then
    G := Space + GpuName + ', driver ' + DriverVer
  else
    G := Space + 'no NVIDIA graphics card found';
  Result := MemoDirInfo + NewLine + NewLine + 'Graphics:' + NewLine + G + NewLine + NewLine +
    'Included runtimes:' + NewLine + Space + 'CUDA 12.8, TensorRT 11.5, Python 3.11, .NET 8, Windows App SDK 1.8' +
    NewLine + NewLine + MemoTasksInfo;
end;

{ stop the app and its engine (python.exe from this install's runtime folder) so their files can be replaced }
procedure StopRunning(const AppDir: String);
var
  Code: Integer;
  Ps1: String;
begin
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /IM SkelaToF.exe /IM KJTTracker.exe', '', SW_HIDE, ewWaitUntilTerminated, Code);
  Ps1 := ExpandConstant('{tmp}\kjt_stop.ps1');
  SaveStringToFile(Ps1, 'Get-CimInstance Win32_Process -Filter "Name=''python.exe''" | Where-Object { $_.ExecutablePath -like ''' +
    AppDir + '\runtime\*'' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }', False);
  Exec('powershell.exe', '-NoProfile -ExecutionPolicy Bypass -File "' + Ps1 + '"', '', SW_HIDE, ewWaitUntilTerminated, Code);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
#ifdef UpdateOnly
var
  Id: AnsiString;
#endif
begin
  Result := '';
#ifdef UpdateOnly
  { an update carries no runtime: it needs an install whose runtime is the one this update was built against }
  if not LoadStringFromFile(ExpandConstant('{app}\runtime\kjt_runtime_id.txt'), Id) then
    Result := 'This update needs {#AppName} to be installed first (no installation found in ' + ExpandConstant('{app}') +
      '). Run the full setup instead. If it was installed "for all users", run this update as administrator; if it ' +
      'was installed "only for me", run it without.'
  else if Trim(String(Id)) <> '{#RuntimeId}' then
    Result := 'This update needs a newer runtime than the one installed. Run the full setup instead.';
  if Result <> '' then exit;
#endif
  StopRunning(ExpandConstant('{app}'));
end;

function InitializeUninstall: Boolean;
begin
  Result := True;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Code: Integer;
  Ps1: String;
begin
  if CurUninstallStep = usUninstall then begin
    Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /IM SkelaToF.exe /IM KJTTracker.exe', '', SW_HIDE, ewWaitUntilTerminated, Code);
    Ps1 := ExpandConstant('{app}\kjt_stop.ps1');
    SaveStringToFile(Ps1, 'Get-CimInstance Win32_Process -Filter "Name=''python.exe''" | Where-Object { $_.ExecutablePath -like ''' +
      ExpandConstant('{app}') + '\runtime\*'' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }', False);
    Exec('powershell.exe', '-NoProfile -ExecutionPolicy Bypass -File "' + Ps1 + '"', '', SW_HIDE, ewWaitUntilTerminated, Code);
    DeleteFile(Ps1);
    { "Start with Windows" (set from the app) must not outlive the app }
    RegDeleteValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Run', '{#AppName}');
    RegDeleteValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Run', 'KJT Body Tracker');
  end;
end;
