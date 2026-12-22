using System.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Shapes;
using Windows.ApplicationModel.DataTransfer;

namespace SkelaToF.Pages;

public sealed partial class DiagnosticsPage : Page
{
    static readonly (string key, string label)[] Stages =
    {
        ("capture", "Capture"), ("upload_remap", "Upload + remap"), ("model", "Frame model"), ("world", "To world"),
        ("tracker", "ID tracker"), ("temporal", "Temporal net"), ("output", "UDP output"), ("total", "Total"), ("preview", "UI preview"),
    };
    readonly Dictionary<string, (Rectangle bar, TextBlock mean, TextBlock p99)> _rows = new();

    public DiagnosticsPage()
    {
        InitializeComponent();
        for (int i = 0; i < Stages.Length; i++)
        {
            StageGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            var name = new TextBlock { Text = Stages[i].label, FontWeight = Stages[i].key == "total" ? Microsoft.UI.Text.FontWeights.SemiBold : Microsoft.UI.Text.FontWeights.Normal };
            var track = new Border { Height = 8, CornerRadius = new CornerRadius(4), Background = new SolidColorBrush(Windows.UI.Color.FromArgb(48, 128, 128, 128)), VerticalAlignment = VerticalAlignment.Center };
            var bar = new Rectangle { Height = 8, RadiusX = 4, RadiusY = 4, HorizontalAlignment = HorizontalAlignment.Left, Width = 0, Fill = (Brush)Application.Current.Resources["AccentFillColorDefaultBrush"] };
            var g = new Grid(); g.Children.Add(track); g.Children.Add(bar);
            var mean = new TextBlock { Text = "–", HorizontalAlignment = HorizontalAlignment.Right };
            var p99 = new TextBlock { Text = "–", HorizontalAlignment = HorizontalAlignment.Right, Foreground = new SolidColorBrush(Windows.UI.Color.FromArgb(255, 138, 138, 138)) };
            Grid.SetRow(name, i); Grid.SetRow(g, i); Grid.SetColumn(g, 1); Grid.SetRow(mean, i); Grid.SetColumn(mean, 2); Grid.SetRow(p99, i); Grid.SetColumn(p99, 3);
            StageGrid.Children.Add(name); StageGrid.Children.Add(g); StageGrid.Children.Add(mean); StageGrid.Children.Add(p99);
            _rows[Stages[i].key] = (bar, mean, p99);
        }
        Loaded += (_, _) =>
        {
            App.StatsChanged += Stats; App.LogAdded += OnLog; App.StateChanged += State;
            LogText.Text = string.Join("\n", App.LogLines.TakeLast(300));
            LogScroll.ChangeView(null, double.MaxValue, null, true);
            State(); Stats();
        };
        Unloaded += (_, _) => { App.StatsChanged -= Stats; App.LogAdded -= OnLog; App.StateChanged -= State; };
    }

    void State()
    {
        var s = App.State;
        Gpu.Text = (string?)s?["gpu"] ?? "–";
        EngineVer.Text = s == null ? "–" : $"v{(string?)s["version"]} · model {(string?)s["model"]?["model_id"] ?? "not loaded"}";
    }

    void Stats()
    {
        var st = App.Stats;
        if (st == null) return;
        Fps.Text = $"{(double?)st["fps"] ?? 0:0.0} fps";
        GpuMem.Text = $"{(double?)st["gpu_used_mb"] ?? 0:N0} / {(double?)st["gpu_total_mb"] ?? 0:N0} MB";
        var tr = st["tracker"];
        TrackerEv.Text = tr == null ? "–" : $"{(int?)tr["entangled"] ?? 0} crossing entries · {(int?)tr["swaps_corrected"] ?? 0} swaps corrected · {(int?)tr["reid"] ?? 0} re-identified";
        var t = st["timings"];
        double scale = Math.Max(10, (double?)t?["total"]?["p99"] ?? 10);
        foreach (var (key, (bar, mean, p99)) in _rows)
        {
            var v = t?[key];
            if (v == null) { mean.Text = "–"; p99.Text = "–"; bar.Width = 0; continue; }
            double m = (double?)v["mean"] ?? 0, p = (double?)v["p99"] ?? 0;
            mean.Text = $"{m:0.00}";
            p99.Text = $"{p:0.00}";
            var w = (StageGrid.ColumnDefinitions[1].ActualWidth > 0 ? StageGrid.ColumnDefinitions[1].ActualWidth : 200);
            bar.Width = Math.Clamp(m / scale, 0, 1) * w;
        }
    }

    void OnLog(string line)
    {
        LogText.Text += (LogText.Text.Length > 0 ? "\n" : "") + line;
        if (LogText.Text.Length > 60000) LogText.Text = LogText.Text[^40000..];
        LogScroll.ChangeView(null, double.MaxValue, null, true);
    }

    async void Bench_Click(object sender, RoutedEventArgs e)
    {
        BenchBtn.IsEnabled = false; BenchRing.IsActive = true; BenchResult.Text = "Running…";
        try
        {
            var r = await App.CallAsync("benchmark", new { frames = 600 });
            var sb = new StringBuilder();
            sb.AppendLine($"{(double?)r?["fps"]:0.0} fps flat-out · {(int?)r?["frames"]} frames · {(string?)r?["gpu"]}");
            sb.AppendLine($"{(string?)r?["source"]}");
            sb.AppendLine();
            sb.AppendLine($"{"stage (ms)",-15}{"mean",7}{"p50",7}{"p99",7}");
            foreach (var (key, label) in Stages)
                if (r?["timings"]?[key] is { } v)
                    sb.AppendLine($"{label,-15}{(double?)v["mean"],7:0.00}{(double?)v["p50"],7:0.00}{(double?)v["p99"],7:0.00}");
            BenchResult.Text = sb.ToString();
        }
        catch (Exception ex) { BenchResult.Text = ex.Message; }
        BenchBtn.IsEnabled = true; BenchRing.IsActive = false;
    }

    async void Restart_Click(object sender, RoutedEventArgs e) => await App.EngineProc.RestartAsync();

    void CopyLog_Click(object sender, RoutedEventArgs e)
    {
        var dp = new DataPackage();
        dp.SetText(LogText.Text);
        Clipboard.SetContent(dp);
    }
}
