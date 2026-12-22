using System.Text.Json.Nodes;
using SkelaToF.Services;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace SkelaToF;

public partial class App : Application
{
    public static MainWindow? Main { get; private set; }
    public static DebugWindow? Debug { get; set; }
    public static AppSettings Settings { get; } = AppSettings.Load();
    public static EngineClient Engine { get; } = new();
    public static EngineProcess EngineProc { get; } = new();
    public static PreviewReader Preview { get; } = new();
    public static DispatcherQueue? UI { get; private set; }
    public static TrayIcon? Tray { get; private set; }
    public static bool Quitting { get; private set; }
    static Mutex? _single;
    static bool _hintShown;

    /// <summary>Latest engine state (status / state event), stats and log, pushed to the pages on the UI thread.</summary>
    public static JsonNode? State { get; private set; }
    public static JsonNode? Stats { get; private set; }
    public static List<string> LogLines { get; } = new();
    public static event Action? StateChanged;
    public static event Action? StatsChanged;
    public static event Action<string>? LogAdded;
    public static event Action? ConnectionChanged;

    public App()
    {
        InitializeComponent();
        UnhandledException += (_, e) => { e.Handled = true; AddLog("UI error: " + e.Exception); };
    }

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        // one app per user: starting it again (shortcut, Start menu) brings the running one to the front instead
        _single = new Mutex(true, @"Local\KJTTracker.SingleInstance", out bool first);
        var showEvent = new EventWaitHandle(false, EventResetMode.AutoReset, @"Local\KJTTracker.Show");
        if (!first)
        {
            showEvent.Set();
            Environment.Exit(0);
            return;
        }
        UI = DispatcherQueue.GetForCurrentThread();
        new Thread(() => { while (showEvent.WaitOne()) UI.TryEnqueue(ShowMain); }) { IsBackground = true }.Start();
        try { Main = new MainWindow(); }
        catch (Exception ex) { AddLog("startup error: " + ex); throw; }
        bool hidden = Environment.GetCommandLineArgs().Contains("--tray");  // started with Windows: tray only
        if (!hidden) Main.Activate();
        CreateTray();
        Engine.EventReceived += OnEngineEvent;
        Engine.ConnectionChanged += () => UI.TryEnqueue(() => ConnectionChanged?.Invoke());
        _ = Engine.RunAsync(async () =>
        {
            if (Settings.AutoStartEngine) await EngineProc.StartAsync();
        });
    }

    static void CreateTray()
    {
        try { StartWithWindows.Migrate(); } catch { }
        try { Tray = new TrayIcon(Path.Combine(AppContext.BaseDirectory, "Assets", "app.ico"), "SkelaToF"); }
        catch (Exception ex) { AddLog("tray icon unavailable: " + ex.Message); return; }
        Tray.Activated += ShowMain;
        Tray.MenuItems = () =>
        {
            bool on = Engine.Connected, lic = (bool?)State?["licensed"] == true;
            bool tracking = (bool?)State?["config"]?["tracking"]?["enabled"] ?? true;
            return new List<TrayIcon.Item?>
            {
                new("Open SkelaToF", ShowMain, Bold: true),
                null,
                new(tracking ? "Pause tracking" : "Resume tracking", async () =>
                {
                    try { await CallAsync("set_config", new { tracking = new { enabled = !tracking } }, refresh: true); } catch { }
                }, Enabled: on && lic),
                new("Start with Windows", () =>
                {
                    try { StartWithWindows.Enabled = !StartWithWindows.Enabled; } catch (Exception ex) { AddLog("start with Windows: " + ex.Message); }
                }, Checked: StartWithWindows.Enabled),
                null,
                new("Quit (stops tracking)", () => _ = QuitAsync()),
            };
        };
        StatsChanged += UpdateTray;
        StateChanged += UpdateTray;
        ConnectionChanged += UpdateTray;
    }

    static bool _wasLost;

    /// <summary>Tray hover text = what the tracker is doing now; a Windows notification when the sensor is lost / back
    /// while the window is hidden.</summary>
    static void UpdateTray()
    {
        if (Tray == null) return;
        string tip;
        bool lost = (bool?)State?["sensor_lost"] == true;
        if (!Engine.Connected) tip = "SkelaToF: engine not running";
        else if ((bool?)State?["licensed"] != true) tip = "SkelaToF: not licensed";
        else if (lost) tip = "SkelaToF: sensor disconnected, reconnecting";
        else if (State?["source"] == null) tip = (bool?)State?["waiting_for_sensor"] == true ? "SkelaToF: waiting for the sensor" : "SkelaToF: no source";
        else if ((bool?)State?["config"]?["tracking"]?["enabled"] == false) tip = "SkelaToF: tracking paused";
        else
        {
            var src = (string?)State?["source"]?["kind"] == "live" ? "sensor" : "recording";
            tip = $"SkelaToF: tracking {(int?)Stats?["people"] ?? 0} people, {(double?)Stats?["fps"] ?? 0:0} fps from the {src}";
        }
        Tray.SetTip(tip);
        if (lost != _wasLost && Main != null && !Main.AppWindow.IsVisible)
            Tray.ShowBalloon(lost ? "Sensor disconnected" : "Sensor back",
                             lost ? "No frames from the sensor. Reconnecting automatically." : "Tracking again.", warning: lost);
        _wasLost = lost;
    }

    public static void ShowMain()
    {
        if (Main == null) return;
        Main.AppWindow.Show();
        Main.Activate();
    }

    /// <summary>Window closed: keep running in the tray (default) or quit.</summary>
    public static void HideMain()
    {
        if (Main == null) return;
        Main.AppWindow.Hide();
        Debug?.Close();
        if (!_hintShown)
        {
            _hintShown = true;
            Tray?.ShowBalloon("SkelaToF is still running",
                              "Tracking continues in the background. Right-click the tray icon to open the app or quit.");
        }
    }

    /// <summary>Quit: stop the engine (tracking and output stop) and close the app.</summary>
    public static async Task QuitAsync()
    {
        if (Quitting) return;
        Quitting = true;
        try { if (Engine.Connected) await Engine.CallAsync("shutdown", null, 3000); } catch { }
        Tray?.Dispose();
        Tray = null;
        Debug?.Close();
        Main?.Close();
        Current.Exit();
    }

    static void OnEngineEvent(JsonNode ev)
    {
        UI?.TryEnqueue(() =>
        {
            switch ((string?)ev["event"])
            {
                case "state":
                    State = ev;
                    StateChanged?.Invoke();
                    break;
                case "stats":
                    Stats = ev;
                    StatsChanged?.Invoke();
                    break;
                case "log":
                    AddLog((string?)ev["msg"] ?? "");
                    break;
            }
        });
    }

    public static void AddLog(string line)
    {
        try
        {
            var dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "KJT");
            Directory.CreateDirectory(dir);
            File.AppendAllText(Path.Combine(dir, "ui.log"), $"{DateTime.Now:HH:mm:ss} {line}{Environment.NewLine}");
        }
        catch { }
        LogLines.Add(line);
        if (LogLines.Count > 1000) LogLines.RemoveAt(0);
        LogAdded?.Invoke(line);
    }

    /// <summary>Calls the engine and refreshes the cached state (for commands that change it).</summary>
    public static void Notify(InfoBarSeverity sev, string title, string msg) => Main?.Notify(sev, title, msg);

    public static async Task<JsonNode?> CallAsync(string cmd, object? args = null, bool refresh = false)
    {
        var r = await Engine.CallAsync(cmd, args);
        if (refresh) await RefreshStateAsync();
        return r;
    }

    public static async Task RefreshStateAsync()
    {
        try
        {
            var s = await Engine.CallAsync("status");
            if (s != null)
            {
                State = s;
                StateChanged?.Invoke();
            }
        }
        catch { }
    }

    public static void ApplyTheme(ElementTheme theme)
    {
        Main?.SetTheme(theme);
        Debug?.SetTheme(theme);
    }
}
