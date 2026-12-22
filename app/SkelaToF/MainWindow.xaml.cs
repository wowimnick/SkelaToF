using SkelaToF.Pages;
using Microsoft.UI;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Animation;

namespace SkelaToF;

public sealed partial class MainWindow : Window
{
    static readonly Dictionary<string, Type> PageMap = new()
    {
        ["overview"] = typeof(OverviewPage), ["sensor"] = typeof(SensorPage), ["calibration"] = typeof(CalibrationPage),
        ["tracking"] = typeof(TrackingPage), ["output"] = typeof(OutputPage), ["license"] = typeof(LicensePage),
        ["diagnostics"] = typeof(DiagnosticsPage), ["settings"] = typeof(SettingsPage),
    };

    public MainWindow()
    {
        InitializeComponent();
        ExtendsContentIntoTitleBar = true;
        SetTitleBar(AppTitleBar);
        AppWindow.TitleBar.PreferredHeightOption = TitleBarHeightOption.Tall;
        AppWindow.SetIcon(Path.Combine(AppContext.BaseDirectory, "Assets", "app.ico"));
        AppWindow.Resize(new Windows.Graphics.SizeInt32(1360, 900));
        SetTheme(ThemeFromSetting(App.Settings.Theme));
        ContentFrame.Navigated += (_, e) =>
        {
            if (e.Content is FrameworkElement page) page.Loaded += (s, _) => Services.UiFix.Apply((DependencyObject)s);
        };
        ContentFrame.Navigate(typeof(OverviewPage));
        App.ConnectionChanged += UpdateEngineStatus;
        App.StateChanged += UpdateEngineStatus;
        App.StateChanged += AnnounceSourceChange;
        App.StatsChanged += UpdateEngineStatus;
        Closed += (_, _) => App.Debug?.Close();
        AppWindow.Closing += (sender, e) =>
        {
            if (App.Quitting) return;
            e.Cancel = true;
            if (App.Settings.CloseToTray && App.Tray != null) App.HideMain();
            else _ = App.QuitAsync();  // no tray: closing the window stops everything
        };
    }

    /// <summary>Pop-up notification at the top right. Success / info close by themselves; errors stay until closed.</summary>
    public void Notify(InfoBarSeverity sev, string title, string msg)
    {
        var bar = new InfoBar { Severity = sev, Title = title, Message = msg, IsOpen = true, IsClosable = true, Margin = new Thickness(0) };
        var card = new Border { Style = (Style)Application.Current.Resources["ToastStyle"], Child = bar,
                                Shadow = new ThemeShadow(), Translation = new System.Numerics.Vector3(0, 0, 32) };
        bar.Closed += (_, _) => Toasts.Children.Remove(card);
        while (Toasts.Children.Count >= 3) Toasts.Children.RemoveAt(0);
        Toasts.Children.Add(card);
        if (sev != InfoBarSeverity.Error)
        {
            var t = DispatcherQueue.CreateTimer();
            t.Interval = TimeSpan.FromSeconds(sev == InfoBarSeverity.Warning ? 9 : 5);
            t.IsRepeating = false;
            t.Tick += (_, _) => Toasts.Children.Remove(card);
            t.Start();
        }
    }

    public static ElementTheme ThemeFromSetting(string s) => s switch
    {
        "Light" => ElementTheme.Light,
        "Dark" => ElementTheme.Dark,
        _ => ElementTheme.Default,
    };

    public void SetTheme(ElementTheme theme)
    {
        Root.RequestedTheme = theme;
        var dark = theme == ElementTheme.Dark || (theme == ElementTheme.Default && Application.Current.RequestedTheme == ApplicationTheme.Dark);
        var tb = AppWindow.TitleBar;
        tb.ButtonBackgroundColor = Colors.Transparent;
        tb.ButtonInactiveBackgroundColor = Colors.Transparent;
        tb.ButtonForegroundColor = dark ? Colors.White : Colors.Black;
        tb.ButtonHoverBackgroundColor = dark ? Windows.UI.Color.FromArgb(24, 255, 255, 255) : Windows.UI.Color.FromArgb(20, 0, 0, 0);
        tb.ButtonHoverForegroundColor = dark ? Colors.White : Colors.Black;
        tb.ButtonInactiveForegroundColor = dark ? Colors.Gray : Colors.DimGray;
    }

    void Nav_SelectionChanged(NavigationView sender, NavigationViewSelectionChangedEventArgs args)
    {
        var tag = args.IsSettingsSelected ? "settings" : (args.SelectedItemContainer?.Tag as string ?? "overview");
        if (PageMap.TryGetValue(tag, out var t) && ContentFrame.CurrentSourcePageType != t)
            ContentFrame.Navigate(t, null, new EntranceNavigationTransitionInfo());
    }

    void Nav_ItemInvoked(NavigationView sender, NavigationViewItemInvokedEventArgs args)
    {
        if (args.InvokedItemContainer?.Tag as string == "debug") OpenDebug();
    }

    public static void OpenDebug()
    {
        if (App.Debug == null)
        {
            App.Debug = new DebugWindow();
            App.Debug.Closed += (_, _) => App.Debug = null;
        }
        App.Debug.Activate();
    }

    public void NavigateTo(string tag)
    {
        foreach (var o in Nav.MenuItems)
            if (o is NavigationViewItem i && (string)i.Tag == tag) Nav.SelectedItem = i;
    }

    string? _lastSource;
    bool _lastLost;

    /// <summary>Pop-up whenever the source changes (live sensor / recording) or the sensor is lost / back, whichever
    /// page is open, so it is always clear what the preview and the output come from.</summary>
    void AnnounceSourceChange()
    {
        var src = App.State?["source"];
        string key = src == null ? "" : $"{(string?)src["kind"]}|{(string?)src["name"]}";
        bool lost = (bool?)App.State?["sensor_lost"] == true;
        if (_lastSource != null && key != _lastSource && src != null)
        {
            if ((string?)src["kind"] == "live")
                Notify(InfoBarSeverity.Success, "Now showing the live sensor", $"Sensor {(string?)src["serial"]}. The recording was closed.");
            else
                Notify(InfoBarSeverity.Informational, "Now showing a recording", (string?)src["name"] ?? "");
        }
        else if (_lastSource != null && key == _lastSource && lost != _lastLost)
        {
            if (lost) Notify(InfoBarSeverity.Warning, "Sensor disconnected", "No frames from the sensor. Reconnecting automatically.");
            else Notify(InfoBarSeverity.Success, "Sensor back", "Frames are arriving again.");
        }
        _lastSource = key;
        _lastLost = lost;
    }

    void UpdateEngineStatus()
    {
        if (!App.Engine.Connected)
        {
            EngineDot.Fill = Status.Error;
            EngineText.Text = "Engine offline";
            return;
        }
        bool lic = (bool?)App.State?["licensed"] == true;
        double fps = (double?)App.Stats?["fps"] ?? 0;
        bool playing = (bool?)App.Stats?["playing"] == true || (string?)App.State?["source"]?["kind"] == "live";
        EngineDot.Fill = !lic ? Status.Warn : Status.Ok;
        double cap = (double?)App.Stats?["capacity_fps"] ?? 0;
        string input = (string?)App.Stats?["source_kind"] == "live" ? "sensor" : "recording";
        bool lost = (bool?)App.State?["sensor_lost"] == true && input == "sensor";
        if (lost) EngineDot.Fill = Status.Error;
        EngineText.Text = lost ? "Sensor disconnected  ·  reconnecting automatically"
            : !lic ? "Unlicensed: tracking disabled"
            : playing && cap > 0 ? $"Tracking {fps:0} fps from {input}  ·  engine speed {cap:0} fps"
            : "Engine ready";
    }
}

/// <summary>Status colours readable on both light and dark backgrounds.</summary>
public static class Status
{
    public static readonly SolidColorBrush Ok = new(Windows.UI.Color.FromArgb(255, 46, 160, 67));
    public static readonly SolidColorBrush Warn = new(Windows.UI.Color.FromArgb(255, 214, 153, 34));
    public static readonly SolidColorBrush Error = new(Windows.UI.Color.FromArgb(255, 229, 83, 75));
    public static readonly SolidColorBrush Idle = new(Windows.UI.Color.FromArgb(255, 138, 138, 138));
    public static readonly SolidColorBrush Live = new(Windows.UI.Color.FromArgb(255, 235, 64, 52));
}
