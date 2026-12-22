using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace SkelaToF.Pages;

public sealed partial class OutputPage : Page
{
    bool _loading;
    long _lastPk = -1;
    DateTime _lastT;

    static readonly string[] JointNames =
    {
        "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_big_toe", "left_small_toe",
        "left_heel", "right_big_toe", "right_small_toe", "right_heel", "right_wrist", "left_wrist", "left_olecranon",
        "right_olecranon", "left_cubital", "right_cubital", "left_acromion", "right_acromion", "neck",
    };

    public OutputPage()
    {
        InitializeComponent();
        Names.Text = "Joint order: " + string.Join(", ", JointNames.Select((n, i) => $"{i} {n}"));
        Loaded += async (_, _) => { App.StateChanged += Load; App.StatsChanged += Stats; Load(); await App.RefreshStateAsync(); };
        Unloaded += (_, _) => { App.StateChanged -= Load; App.StatsChanged -= Stats; };
    }

    void Load()
    {
        var o = App.State?["config"]?["output"];
        if (o == null) return;
        _loading = true;
        Enabled.IsOn = (bool?)o["enabled"] ?? true;
        Mirror.IsOn = (bool?)o["mirror"] ?? false;
        Host.Text = (string?)o["host"] ?? "127.0.0.1";
        Port.Value = (int?)o["port"] ?? 9100;
        DestVal.Text = $"{Host.Text}:{Port.Value}";
        _loading = false;
    }

    void Stats()
    {
        long pk = (long?)App.Stats?["packets"] ?? 0;
        PktVal.Text = $"{pk:N0}";
        var now = DateTime.UtcNow;
        if (_lastPk >= 0)
        {
            var dt = (now - _lastT).TotalSeconds;
            if (dt > 0.2) RateVal.Text = $"{Math.Max(0, pk - _lastPk) / dt:0}";
        }
        _lastPk = pk; _lastT = now;
    }

    async void Enabled_Toggled(object sender, RoutedEventArgs e)
    {
        if (_loading) return;
        try { await App.CallAsync("set_config", new { output = new { enabled = Enabled.IsOn } }); } catch { }
    }

    async void Mirror_Toggled(object sender, RoutedEventArgs e)
    {
        if (_loading) return;
        try { await App.CallAsync("set_config", new { output = new { mirror = Mirror.IsOn } }); } catch { }
    }

    async void Apply_Click(object sender, RoutedEventArgs e)
    {
        var host = string.IsNullOrWhiteSpace(Host.Text) ? "127.0.0.1" : Host.Text.Trim();
        if (!System.Net.IPAddress.TryParse(host, out _))
        {
            App.Notify(InfoBarSeverity.Error, "Invalid address", "Enter an IPv4 address such as 127.0.0.1 or 192.168.1.20.");
            return;
        }
        try
        {
            await App.CallAsync("set_config", new { output = new { host, port = double.IsNaN(Port.Value) ? 9100 : (int)Port.Value } });
            App.Notify(InfoBarSeverity.Success, "Output updated", $"Sending to {host}:{Port.Value}");
        }
        catch (Exception ex) { App.Notify(InfoBarSeverity.Error, "Error", ex.Message); }
    }
}
