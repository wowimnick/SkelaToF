using SkelaToF.Services;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace SkelaToF.Pages;

public sealed partial class OverviewPage : Page
{
    bool _loading;

    public OverviewPage()
    {
        InitializeComponent();
        _ = new PreviewPresenter(this, PreviewImage, NoPreview, f =>
        {
            var total = (int?)f.Meta?["total"] ?? 0;
            FrameText.Text = (string?)f.Meta?["source_kind"] == "live" ? $"Live  ·  frame {f.Index:N0}"
                : total > 0 ? $"Recording  ·  frame {f.Index + 1} / {total}" : $"Frame {f.Index}";
        });
        Loaded += (_, _) =>
        {
            App.StateChanged += Refresh; App.StatsChanged += RefreshStats; App.ConnectionChanged += Refresh;
            Refresh(); RefreshStats();
        };
        Unloaded += (_, _) => { App.StateChanged -= Refresh; App.StatsChanged -= RefreshStats; App.ConnectionChanged -= Refresh; };
    }

    void Refresh()
    {
        var s = App.State;
        bool on = App.Engine.Connected;
        EngineDot.Fill = on ? Status.Ok : Status.Error;
        EngineVal.Text = on ? "Running" : "Offline";
        EngineSub.Text = on ? $"v{(string?)s?["version"]} · {(string?)s?["gpu"]}" : "Starting the engine…";

        var src = s?["source"];
        bool live = (string?)src?["kind"] == "live", lost = live && (bool?)s?["sensor_lost"] == true;
        SourceDot.Fill = src == null ? Status.Idle : lost ? Status.Error : live ? Status.Live : Status.Ok;
        bool waiting = src == null && (bool?)s?["waiting_for_sensor"] == true;
        if (waiting) SourceDot.Fill = Status.Warn;
        SourceVal.Text = waiting ? "Waiting for the sensor" : src == null ? "None" : lost ? "Sensor disconnected" : live ? "Live sensor" : "Recording";
        SourceSub.Text = waiting ? "It is used as soon as it is connected" : src == null ? "Open a recording or connect the sensor"
            : lost ? "Reconnecting automatically…"
            : live ? $"Serial {(string?)src["serial"]}  ·  {(int?)src["w"]} x {(int?)src["h"]}{((bool?)src["has_ir"] == true ? " · depth + IR" : "")}"
            : (string?)src["name"] ?? "";
        PlayButton.Visibility = live ? Visibility.Collapsed : Visibility.Visible;  // a live sensor cannot be paused

        bool lic = (bool?)s?["licensed"] == true;
        LicDot.Fill = !on ? Status.Idle : lic ? Status.Ok : Status.Error;
        LicVal.Text = !on ? "Unknown" : lic ? "Licensed" : (string?)s?["model_status"] == "building" ? "Preparing" : "Not licensed";
        LicSub.Text = lic ? $"{(string?)s?["license"]?["customer"]} · until {(string?)s?["license"]?["expires"] ?? "never"}" : (string?)s?["license_error"] ?? "";

        var o = s?["config"]?["output"];
        bool outOn = (bool?)o?["enabled"] == true;
        OutDot.Fill = outOn && lic ? Status.Ok : Status.Idle;
        OutVal.Text = outOn ? "UDP" : "Off";
        OutSub.Text = o == null ? "" : $"{(string?)o["host"]}:{(int?)o["port"]}";

        _loading = true;
        TrackingToggle.IsOn = (bool?)s?["config"]?["tracking"]?["enabled"] ?? true;
        TrackingToggle.IsEnabled = lic;
        _loading = false;

        if (on && lost) { Banner.Severity = InfoBarSeverity.Warning; Banner.Title = "Sensor disconnected"; Banner.Message = "No frames from the sensor. Check the USB and power cables; it reconnects automatically when the sensor is back."; Banner.IsOpen = true; }
        else if (!on) { Banner.Severity = InfoBarSeverity.Informational; Banner.Title = "Connecting to the tracking engine"; Banner.Message = "The engine starts automatically; check Settings if it does not."; Banner.IsOpen = true; }
        else if (!lic && (string?)s?["model_status"] == "building") { Banner.Severity = InfoBarSeverity.Informational; Banner.Title = "Preparing the model for this GPU"; Banner.Message = (string?)s?["license_error"] ?? ""; Banner.IsOpen = true; }
        else if (!lic) { Banner.Severity = InfoBarSeverity.Error; Banner.Title = "Not licensed"; Banner.Message = "Tracking is disabled until a license for this machine is installed (License page)."; Banner.IsOpen = true; }
        else Banner.IsOpen = false;
    }

    void RefreshStats()
    {
        var st = App.Stats;
        if (st == null) return;
        double fps = (double?)st["fps"] ?? 0, cap = (double?)st["capacity_fps"] ?? 0;
        FpsVal.Text = $"{fps:0}";
        CapVal.Text = cap > 0 ? $"{cap:0}" : "–";
        InputLabel.Text = (string?)st["source_kind"] == "live" ? "Sensor frame rate" : "Recording frame rate";
        LatVal.Text = st["timings"]?["total"]?["mean"] is { } p ? $"{(double)p:0.0} ms" : "–";
        PeopleVal.Text = $"{(int?)st["people"] ?? 0}";
        PacketsVal.Text = $"{(long?)st["packets"] ?? 0:N0}";
        bool playing = (bool?)st["playing"] == true;
        PlayIcon.Glyph = playing ? "" : "";
        PlayText.Text = playing ? "Pause" : "Play";
    }

    async void TrackingToggle_Toggled(object sender, RoutedEventArgs e)
    {
        if (_loading) return;
        try { await App.CallAsync("set_config", new { tracking = new { enabled = TrackingToggle.IsOn } }); } catch { }
    }

    async void PlayButton_Click(object sender, RoutedEventArgs e)
    {
        try { await App.CallAsync((bool?)App.Stats?["playing"] == true ? "pause" : "play"); } catch { }
    }

    void Source_Click(object sender, RoutedEventArgs e) => App.Main?.NavigateTo("sensor");
    void Debug_Click(object sender, RoutedEventArgs e) => MainWindow.OpenDebug();
}
