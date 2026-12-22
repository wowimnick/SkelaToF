using SkelaToF.Services;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Windows.Storage.Pickers;

namespace SkelaToF.Pages;

public sealed class RecItem
{
    public string Path { get; init; } = "";
    public string Label { get; init; } = "";
}

public sealed partial class SensorPage : Page
{
    bool _loading;

    public SensorPage()
    {
        InitializeComponent();
        _ = new PreviewPresenter(this, PreviewImage, NoPreview);
        Loaded += async (_, _) =>
        {
            App.StateChanged += Load;
            Load();
            await LoadRecordings();
        };
        Unloaded += (_, _) => App.StateChanged -= Load;
    }

    void Load()
    {
        var c = App.State?["config"];
        if (c == null) return;
        _loading = true;
        FlipH.IsOn = (bool?)c["sensor"]?["flip_h"] ?? false;
        FlipV.IsOn = (bool?)c["sensor"]?["flip_v"] ?? false;
        UseIr.IsOn = (bool?)c["sensor"]?["use_ir"] ?? true;
        var src = App.State?["source"];
        bool live = (string?)src?["kind"] == "live", lost = live && (bool?)App.State?["sensor_lost"] == true;
        LiveDesc.Text = lost ? "Disconnected: no frames from the sensor. Reconnecting automatically; check the USB and power cables."
            : live ? $"Connected and in use: sensor {(string?)src?["serial"]} · NFOV unbinned, 30 fps"
            : "Orbbec Femto Bolt · NFOV unbinned, 30 fps";
        LiveButton.Content = live ? "Reconnect" : "Connect";
        bool? hasIr = (bool?)App.State?["source"]?["has_ir"];
        IrDesc.Text = "Helps tell front from back and find people in the dark." + (hasIr == false ? " This recording has no infrared stream, so it has no effect here." : "");
        MinD.Value = (double?)c["sensor"]?["min_depth_m"] ?? 0.5;
        MaxD.Value = (double?)c["sensor"]?["max_depth_m"] ?? 6.0;
        MinText.Text = $"{MinD.Value:0.0} m"; MaxText.Text = $"{MaxD.Value:0.0} m";
        _loading = false;
    }

    async Task LoadRecordings()
    {
        try
        {
            var list = await App.CallAsync("list_recordings") as System.Text.Json.Nodes.JsonArray;
            var items = new List<RecItem>();
            foreach (var r in list ?? new())
                items.Add(new RecItem
                {
                    Path = (string)r!["path"]!,
                    Label = $"{(string?)r["name"]}  ·  {(int?)r["frames"]} frames @ {(double?)r["fps"]:0} fps{((bool?)r["has_ir"] == true ? " · depth + IR" : " · depth")}",
                });
            RecBox.ItemsSource = items;
            var cur = (string?)App.State?["source"]?["path"];
            RecBox.SelectedItem = items.FirstOrDefault(i => i.Path == cur);
        }
        catch (Exception ex) { Show(InfoBarSeverity.Warning, "Could not list recordings", ex.Message); }
    }

    void Show(InfoBarSeverity sev, string title, string msg)
    {
        App.Notify(sev, title, msg);
    }

    async void OpenRec_Click(object sender, RoutedEventArgs e)
    {
        if (RecBox.SelectedItem is not RecItem r) return;
        await Open(r.Path);
    }

    async Task Open(string path)
    {
        try
        {
            await App.CallAsync("open_recording", new { path, play = true }, refresh: true);  // main window announces it
        }
        catch (Exception ex) { Show(InfoBarSeverity.Error, "Could not open the recording", ex.Message); }
    }

    async void Browse_Click(object sender, RoutedEventArgs e)
    {
        var p = new FileOpenPicker();
        WinRT.Interop.InitializeWithWindow.Initialize(p, WinRT.Interop.WindowNative.GetWindowHandle(App.Main));
        p.FileTypeFilter.Add(".kjrec");
        var f = await p.PickSingleFileAsync();
        if (f != null) await Open(f.Path);
    }

    async void Live_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            bool wasLive = (string?)App.State?["source"]?["kind"] == "live";
            await App.CallAsync("open_live", null, refresh: true);  // main window announces a switch to the sensor
            if (wasLive) Show(InfoBarSeverity.Success, "Sensor reconnected", (string?)App.State?["source"]?["name"] ?? "");
        }
        catch (Exception ex) { Show(InfoBarSeverity.Error, "Sensor not available", ex.Message); }
    }

    async void UseIr_Toggled(object sender, RoutedEventArgs e)
    {
        if (_loading) return;
        try { await App.CallAsync("set_config", new { sensor = new { use_ir = UseIr.IsOn } }); } catch { }
    }

    async void Mount_Changed(object sender, RoutedEventArgs e)
    {
        if (_loading) return;
        try { await App.CallAsync("set_config", new { sensor = new { rotate = 0, flip_h = FlipH.IsOn, flip_v = FlipV.IsOn } }); }
        catch (Exception ex) { Show(InfoBarSeverity.Error, "Could not apply", ex.Message); }
    }

    CancellationTokenSource? _rangeCts;

    async void Range_Changed(object sender, Microsoft.UI.Xaml.Controls.Primitives.RangeBaseValueChangedEventArgs e)
    {
        if (MinText == null || MaxText == null) return;
        MinText.Text = $"{MinD.Value:0.0} m"; MaxText.Text = $"{MaxD.Value:0.0} m";
        if (_loading) return;
        _rangeCts?.Cancel();
        var cts = _rangeCts = new CancellationTokenSource();
        try { await Task.Delay(200, cts.Token); } catch { return; }
        double lo = Math.Min(MinD.Value, MaxD.Value - 0.5), hi = Math.Max(MaxD.Value, MinD.Value + 0.5);
        try { await App.CallAsync("set_config", new { sensor = new { min_depth_m = Math.Round(lo, 2), max_depth_m = Math.Round(hi, 2) } }); } catch { }
    }

    async void Detect_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var r = await App.CallAsync("calibrate_floor", new { apply = false });
            if ((bool?)r?["sideways"] == true)
            {
                DetectText.Text = "The sensor seems to be mounted on its side. Mount it level (upright or upside down).";
                Show(InfoBarSeverity.Warning, "Sensor on its side", "Only upright or upside-down mounting is supported.");
                return;
            }
            bool flip = (bool?)r?["suggested_flip_v"] == true;
            DetectText.Text = flip ? "Upside down: both flips turned on." : "Upright: no flips needed.";
            if (FlipH.IsOn != flip || FlipV.IsOn != flip)
            {
                _loading = true; FlipH.IsOn = flip; FlipV.IsOn = flip; _loading = false;
                Mount_Changed(this, new RoutedEventArgs());
                Show(InfoBarSeverity.Success, flip ? "Upside-down mount detected" : "Upright mount detected", flip ? "Both flips are now on." : "Both flips are now off.");
            }
            else Show(InfoBarSeverity.Success, "Mounting looks right", "The floor is already at the bottom of the view.");
        }
        catch (Exception ex) { Show(InfoBarSeverity.Warning, "Floor not found", ex.Message); }
    }
}
