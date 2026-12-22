using System.Text.Json.Nodes;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace SkelaToF.Pages;

public sealed partial class CalibrationPage : Page
{
    bool _loading = true;
    CancellationTokenSource? _debounce;

    public CalibrationPage()
    {
        InitializeComponent();
        Loaded += async (_, _) => { App.StateChanged += Load; Load(); await App.RefreshStateAsync(); };
        Unloaded += (_, _) => App.StateChanged -= Load;
    }

    void Load()
    {
        var s = App.State;
        var cal = s?["config"]?["calibration"];
        if (cal == null) return;
        _loading = true;
        var saved = s?["floor_saved"];
        var fl = saved ?? s?["floor_auto"];
        bool assumed = (bool?)fl?["assumed"] == true;
        bool fromPeople = (bool?)fl?["from_people"] == true;
        bool gravity = (string?)fl?["method"] == "gravity";
        FloorSrc.Text = saved != null ? "Calibrated" : fl == null ? "None" : (bool?)fl?["from_recording"] == true ? "From recording"
            : fromPeople ? "From people" : assumed ? "Guessed" : gravity ? "Automatic (gravity)" : "Automatic";
        double shift = (double?)s?["floor_shift"] ?? 0;
        FloorShift.Value = shift;
        FloorNote.Text = saved != null || (bool?)fl?["from_recording"] == true
            ? "Only needed when the floor cannot be seen (for example hidden behind a table). Positive = the floor is lower than detected."
            : fromPeople
            ? "The depth shows no usable floor (a dark floor that returns no depth, a floor out of view, or a table in front), so it was fitted to where people's feet are. Calibrate when the floor is visible, or correct the height here. Positive = lower."
            : assumed
            ? "No floor visible in the depth yet: a guess is used until people are seen, then their feet give the floor. Calibrate when the floor is visible for the most accurate result."
            : "Measured from the depth" + ((bool?)fl?["people_checked"] == true ? " and checked against where people stand." : "; it is checked against where people stand once they are seen.") + " Positive = the floor is lower than detected.";
        if (fl?["n"] is JsonArray n && n.Count == 3)
        {
            double nx = (double)n[0]!, ny = (double)n[1]!, nz = (double)n[2]!, d = (double?)fl["d"] ?? 0;
            HeightVal.Text = $"{d + ((double?)s?["floor_shift"] ?? 0):0.00} m";
            PitchVal.Text = $"{Math.Round(Math.Asin(Math.Clamp(nz, -1, 1)) * 180 / Math.PI) + 0.0:0}°";
            RollVal.Text = $"{Math.Round(Math.Atan2(nx, -ny) * 180 / Math.PI) + 0.0:0}°";
        }
        AutoFloor.IsChecked = (bool?)cal["auto_floor"] ?? true;
        var off = cal["offset"] as JsonArray;
        OffX.Value = (double?)off?[0] ?? 0; OffY.Value = (double?)off?[1] ?? 0; OffZ.Value = (double?)off?[2] ?? 0;
        Yaw.Value = (double?)cal["yaw_deg"] ?? 0;
        var pa = cal["play_area"];
        AreaOn.IsOn = (bool?)pa?["enabled"] ?? false;
        AreaMin.Value = (double?)pa?["min_z"] ?? 0.8; AreaMax.Value = (double?)pa?["max_z"] ?? 5.5;
        AreaW.Value = 2 * ((double?)pa?["half_width"] ?? 3);
        AreaCx.Value = (double?)pa?["center_x"] ?? 0;
        // background
        var bg = s?["background"];
        bool live = (string?)s?["source"]?["kind"] == "live";
        BgOn.IsOn = (bool?)s?["config"]?["background"]?["enabled"] ?? true;
        BgCaptureText.Text = live ? "Capture empty room" : "Build from recording";
        bool hasSrc = s?["source"] != null;
        BgCapture.IsEnabled = hasSrc && !BgBusy.IsActive;
        BgClear.IsEnabled = bg?["created"] != null;
        BgStatus.Text = !hasSrc ? "Open a recording or connect the sensor first."
            : (bool?)bg?["stale"] == true ? "Out of date: the sensor flips were changed after it was captured. Capture it again."
            : (bool?)bg?["available"] == true ? $"Captured {(string?)bg?["created"]} · {(string?)bg?["method"]} · covers {(double?)bg?["coverage"] * 100:0}% of the view" + ((bool?)bg?["active"] == true ? "" : " · switched off")
            : live ? "None yet. Make sure nobody is in view, then press Capture (takes about 2 seconds)."
                   : "None yet. For a recording it is built from the whole clip: people who move are left out, people who never move stay in.";
        _loading = false;
    }

    void Show(InfoBarSeverity sev, string title, string msg) => App.Notify(sev, title, msg);

    async void Detect_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var r = await App.CallAsync("calibrate_floor", new { apply = true }, refresh: true);
            Show(InfoBarSeverity.Success, "Floor saved", $"Sensor {(double?)r?["height_m"]:0.00} m above the floor, tilted {(double?)r?["pitch_deg"]:0}°. {(double?)r?["inliers"] * 100:0}% of the view is floor.");
        }
        catch (Exception ex) { Show(InfoBarSeverity.Error, "Floor not found", ex.Message); }
    }

    async void Reset_Click(object sender, RoutedEventArgs e)
    {
        try { await App.CallAsync("reset_floor", null, refresh: true); Show(InfoBarSeverity.Informational, "Calibration cleared", "The floor is detected automatically again."); }
        catch (Exception ex) { Show(InfoBarSeverity.Error, "Error", ex.Message); }
    }

    async void Auto_Toggled(object sender, RoutedEventArgs e)
    {
        if (_loading) return;
        try { await App.CallAsync("set_config", new { calibration = new { auto_floor = AutoFloor.IsChecked == true } }); } catch { }
    }

    static double V(NumberBox b, double d = 0) => double.IsNaN(b.Value) ? d : b.Value;

    async Task Debounced(Func<Task> act)
    {
        if (_loading) return;
        _debounce?.Cancel();
        var cts = _debounce = new CancellationTokenSource();
        try { await Task.Delay(250, cts.Token); } catch { return; }
        try { await act(); } catch (Exception ex) { Show(InfoBarSeverity.Error, "Could not apply", ex.Message); }
    }

    async void Origin_Changed(NumberBox sender, NumberBoxValueChangedEventArgs args) =>
        await Debounced(() => App.CallAsync("set_config", new { calibration = new { offset = new[] { V(OffX), V(OffY), V(OffZ) }, yaw_deg = V(Yaw) } }));

    async void FloorShift_Changed(NumberBox sender, NumberBoxValueChangedEventArgs args) =>
        await Debounced(() => App.CallAsync("set_config", new { calibration = new { floor_shift_m = Math.Round(V(FloorShift), 3) } }));

    async void AreaNum_Changed(NumberBox sender, NumberBoxValueChangedEventArgs args) => await SaveArea();
    async void Area_Changed(object sender, RoutedEventArgs e) => await SaveArea();

    Task SaveArea() => Debounced(() => App.CallAsync("set_config", new
    {
        calibration = new { play_area = new { enabled = AreaOn.IsOn, min_z = V(AreaMin, 0.8), max_z = V(AreaMax, 5.5), half_width = V(AreaW, 6) / 2, center_x = V(AreaCx) } },
    }));

    async void BgOn_Toggled(object sender, RoutedEventArgs e)
    {
        if (_loading) return;
        try { await App.CallAsync("set_config", new { background = new { enabled = BgOn.IsOn } }); } catch { }
    }

    async void BgCapture_Click(object sender, RoutedEventArgs e)
    {
        BgBusy.IsActive = true; BgCapture.IsEnabled = false;
        try
        {
            var r = await App.CallAsync("capture_background", new { frames = 60 }, refresh: true);
            Show(InfoBarSeverity.Success, "Background captured", $"{(int?)r?["frames"]} frames, covers {(double?)r?["coverage"] * 100:0}% of the view.");
        }
        catch (Exception ex) { Show(InfoBarSeverity.Error, "Could not capture the background", ex.Message); }
        finally { BgBusy.IsActive = false; Load(); }
    }

    async void BgClear_Click(object sender, RoutedEventArgs e)
    {
        try { await App.CallAsync("clear_background", null, refresh: true); Show(InfoBarSeverity.Informational, "Background cleared", "Tracking continues without it."); }
        catch (Exception ex) { Show(InfoBarSeverity.Error, "Error", ex.Message); }
    }
}
