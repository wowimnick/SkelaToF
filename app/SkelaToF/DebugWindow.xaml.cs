using System.Text.Json.Nodes;
using SkelaToF.Pages;
using SkelaToF.Services;
using Microsoft.UI;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Controls.Primitives;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;
using Microsoft.UI.Xaml.Shapes;
using Microsoft.Web.WebView2.Core;
using Windows.Storage.Pickers;

namespace SkelaToF;

/// <summary>Separate window: 3D human models (WebView2 + three.js), depth + IR with 2D skeletons, track list, timeline.</summary>
public sealed partial class DebugWindow : Window
{
    readonly PreviewReader _reader = new();
    readonly DispatcherQueueTimer _timer;
    PreviewReader.Frame? _frame;
    WriteableBitmap? _depthBmp, _irBmp;
    uint[] _px = Array.Empty<uint>(), _pxIr = Array.Empty<uint>();
    bool _webReady, _settingTimeline, _loadingRecs;
    ushort[] _small = new ushort[160 * 144];
    byte[] _smallBytes = new byte[160 * 144 * 2];
    int _tick;
    CancellationTokenSource? _seekCts;

    public DebugWindow()
    {
        InitializeComponent();
        ExtendsContentIntoTitleBar = true;
        SetTitleBar(TitleBarArea);
        AppWindow.SetIcon(System.IO.Path.Combine(AppContext.BaseDirectory, "Assets", "app.ico"));
        AppWindow.Resize(new Windows.Graphics.SizeInt32(1600, 980));
        SetTheme(MainWindow.ThemeFromSetting(App.Settings.Theme));
        _timer = DispatcherQueue.CreateTimer();
        _timer.Interval = TimeSpan.FromMilliseconds(16);
        _timer.Tick += (_, _) => Tick();
        _timer.Start();
        App.StatsChanged += OnStats;
        App.StateChanged += OnState;
        Closed += (_, _) => { _timer.Stop(); App.StatsChanged -= OnStats; App.StateChanged -= OnState; _reader.Reset(); };
        Root.KeyDown += (_, e) => { if (e.Key == Windows.System.VirtualKey.Space) { Play_Click(this, new RoutedEventArgs()); e.Handled = true; } };
        _ = InitWebAsync();
        _ = LoadRecordingsAsync();
        OnState();
    }

    public void SetTheme(ElementTheme theme)
    {
        Root.RequestedTheme = theme;
        bool dark = theme == ElementTheme.Dark || (theme == ElementTheme.Default && Application.Current.RequestedTheme == ApplicationTheme.Dark);
        var tb = AppWindow.TitleBar;
        tb.ButtonBackgroundColor = Colors.Transparent;
        tb.ButtonInactiveBackgroundColor = Colors.Transparent;
        tb.ButtonForegroundColor = dark ? Colors.White : Colors.Black;
        tb.ButtonHoverBackgroundColor = dark ? Windows.UI.Color.FromArgb(24, 255, 255, 255) : Windows.UI.Color.FromArgb(20, 0, 0, 0);
        if (_webReady) Post(new JsonObject { ["type"] = "theme", ["theme"] = dark ? "dark" : "light" });
    }

    bool IsDark => Root.ActualTheme == ElementTheme.Dark;

    async Task InitWebAsync()
    {
        try
        {
            var udf = System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "KJT", "WebView2");
            var env = await CoreWebView2Environment.CreateWithOptionsAsync(null, udf, new CoreWebView2EnvironmentOptions());
            await Web.EnsureCoreWebView2Async(env);
            var dir = System.IO.Path.Combine(AppContext.BaseDirectory, "Assets", "viewer3d");
            Web.CoreWebView2.SetVirtualHostNameToFolderMapping("kjt.viewer", dir, CoreWebView2HostResourceAccessKind.Allow);
            Web.CoreWebView2.Settings.AreDevToolsEnabled = true;
            Web.CoreWebView2.Settings.IsStatusBarEnabled = false;
            Web.CoreWebView2.Settings.AreDefaultContextMenusEnabled = false;
            Web.CoreWebView2.WebMessageReceived += Web_Message;
            Web.NavigationCompleted += (_, _) =>
            {
                _webReady = true;
                WebMsg.Visibility = Visibility.Collapsed;
                Post(new JsonObject { ["type"] = "theme", ["theme"] = IsDark ? "dark" : "light" });
                Options_Click(this, new RoutedEventArgs());
            };
            Web.Source = new Uri("https://kjt.viewer/index.html");
        }
        catch (Exception ex) { WebMsg.Text = "3D view unavailable: " + ex.Message; }
    }

    /// <summary>play area dragged in the 3D view (only trusted from our own page)</summary>
    async void Web_Message(CoreWebView2 sender, CoreWebView2WebMessageReceivedEventArgs e)
    {
        if (!e.Source.StartsWith("https://kjt.viewer/")) return;
        try
        {
            var m = JsonNode.Parse(e.TryGetWebMessageAsString());
            if ((string?)m?["type"] != "area") return;
            double C(string k, double lo, double hi) => Math.Clamp((double?)m[k] ?? 0, lo, hi);
            await App.CallAsync("set_config", new
            {
                calibration = new { play_area = new { center_x = C("center_x", -8, 8), half_width = C("half_width", 0.3, 8), min_z = C("min_z", 0, 10), max_z = C("max_z", 0.5, 10) } },
            });
        }
        catch { }
    }

    void Post(JsonNode msg)
    {
        try { Web.CoreWebView2?.PostWebMessageAsString(msg.ToJsonString()); } catch { }
    }

    async Task LoadRecordingsAsync()
    {
        for (int i = 0; i < 20 && !App.Engine.Connected; i++) await Task.Delay(500);
        try
        {
            var list = await App.CallAsync("list_recordings") as JsonArray;
            var items = (list ?? new()).Select(r => new RecItem
            {
                Path = (string)r!["path"]!,
                Label = $"{(string?)r["name"]}  ·  {(int?)r["frames"]} fr{((bool?)r["has_ir"] == true ? " · IR" : "")}",
            }).ToList();
            _loadingRecs = true;
            RecBox.ItemsSource = items;
            RecBox.SelectedItem = items.FirstOrDefault(x => x.Path == (string?)App.State?["source"]?["path"]);
            _loadingRecs = false;
        }
        catch { }
    }

    string? _lastSource;

    void OnState()
    {
        var src = App.State?["source"];
        var path = (string?)src?["path"] ?? (string?)src?["name"];
        if (path != _lastSource) { _lastSource = path; if (_webReady) Post(new JsonObject { ["type"] = "reset" }); }
        SourceTitle.Text = src == null ? "No source" : $"· {(string?)src["name"]}";
        LoopBtn.IsChecked = (bool?)App.State?["config"]?["playback"]?["loop"] ?? true;
    }

    void OnStats()
    {
        var st = App.Stats;
        if (st == null) return;
        bool playing = (bool?)st["playing"] == true;
        PlayIcon.Glyph = playing ? "" : "";
        var t = st["timings"];
        PerfText.Text = $"engine {(double?)st["fps"] ?? 0,5:0.0} fps · model {(double?)t?["model"]?["p50"] ?? 0:0.0} ms · total {(double?)t?["total"]?["p50"] ?? 0:0.0} ms (p99 {(double?)t?["total"]?["p99"] ?? 0:0.0})";
    }

    void Tick()
    {
        var f = _reader.TryRead(_frame, wantIr: true);
        if (f == null) return;
        _frame = f;
        int w = f.W, h = f.H;
        if (_depthBmp == null || _depthBmp.PixelWidth != w)
        {
            _depthBmp = new WriteableBitmap(w, h); _irBmp = new WriteableBitmap(w, h);
            _px = new uint[w * h]; _pxIr = new uint[w * h];
            DepthImg.Source = _depthBmp; IrImg.Source = _irBmp;
        }
        Render.Depth(f.Depth, _px);
        bool areaOn = (bool?)f.Meta?["area"]?["enabled"] == true;
        if (areaOn) Render.Polyline(_px, w, h, f.Meta?["area"]?["uv"] as JsonArray, 0xFFFFC83D, 2.5f);
        Render.Arrow(_px, w, h, f.Meta?["axis_x_uv"] as JsonArray, 0xFFFF5A5A);
        Render.Arrow(_px, w, h, f.Meta?["axis_z_uv"] as JsonArray, 0xFF4C9DFF);
        Render.Skeletons(_px, w, h, f.Meta, 2.0f);
        Render.Blit(_depthBmp, _px);
        if (f.HasIr)
        {
            Render.Ir(f.Ir, _pxIr);
            Render.Skeletons(_pxIr, w, h, f.Meta, 2.0f);
            Render.Blit(_irBmp!, _pxIr);
        }
        NoIr.Visibility = f.HasIr ? Visibility.Collapsed : Visibility.Visible;
        IrImg.Visibility = f.HasIr ? Visibility.Visible : Visibility.Collapsed;
        DepthInfo.Text = $"{w}×{h} · 0.5–6 m";
        IrInfo.Text = f.HasIr ? $"{w}×{h} · 850 nm active IR" : "";

        var m = f.Meta;
        int total = (int?)m?["total"] ?? 0;
        FrameText.Text = total > 0 ? $"{f.Index + 1,4} / {total}" : $"frame {f.Index}";
        if (total > 0)
        {
            _settingTimeline = true;
            Timeline.Maximum = total - 1;
            Timeline.Value = f.Index;
            _settingTimeline = false;
        }
        if (_webReady) SendFrame(f);
        if (++_tick % 3 == 0) UpdateTracks(m);
    }

    void SendFrame(PreviewReader.Frame f)
    {
        // 4x downsampled depth for the point cloud (160 x 144)
        int W = f.W, H = f.H, sw = 160, sh = 144;
        for (int v = 0; v < sh; v++)
            for (int u = 0; u < sw; u++)
                _small[v * sw + u] = (u * 4 < W && v * 4 < H) ? f.Depth[(v * 4) * W + u * 4] : (ushort)0;
        Buffer.BlockCopy(_small, 0, _smallBytes, 0, _smallBytes.Length);
        var m = f.Meta;
        var msg = new JsonObject
        {
            ["type"] = "frame",
            ["frame"] = (long)f.Index + 1,
            ["total"] = (int?)m?["total"] ?? 0,
            ["licensed"] = (bool?)m?["licensed"] ?? false,
            ["intr"] = m?["intr"]?.DeepClone(),
            ["m"] = m?["virt_to_world"]?.DeepClone(),
            ["pc"] = CloudBtn.IsChecked == true ? Convert.ToBase64String(_smallBytes) : null,
            ["people"] = m?["people"]?.DeepClone(),
            ["area"] = m?["area"]?.DeepClone(),
            ["o2b"] = m?["o2b"]?.DeepClone(),
            ["floor_y"] = (double?)m?["floor_y"] ?? 0,
        };
        Post(msg);
    }

    void UpdateTracks(JsonNode? m)
    {
        var people = m?["people"] as JsonArray;
        int n = people?.Count ?? 0;
        TrackCount.Text = n == 0 ? "" : $"{n} on screen";
        NoTracks.Visibility = n == 0 ? Visibility.Visible : Visibility.Collapsed;
        TrackList.Children.Clear();
        if (people == null) return;
        foreach (var p in people.OrderBy(x => (int?)x?["slot"] ?? 99))
        {
            var slot = (int?)p?["slot"];
            bool unc = (bool?)p?["uncertain"] == true;
            var g = new Grid { ColumnSpacing = 10, Padding = new Thickness(10, 8, 10, 8), CornerRadius = new CornerRadius(6), Background = new SolidColorBrush(Windows.UI.Color.FromArgb(28, 128, 128, 128)) };
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            g.ColumnDefinitions.Add(new ColumnDefinition());
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            g.Children.Add(new Ellipse { Width = 12, Height = 12, Fill = new SolidColorBrush(Render.SlotColor(slot)), VerticalAlignment = VerticalAlignment.Center });
            var info = new StackPanel();
            info.Children.Add(new TextBlock { Text = $"Player {slot?.ToString() ?? "–"}  ·  ID {(int?)p?["id"]}", FontWeight = Microsoft.UI.Text.FontWeights.SemiBold });
            var h = (double?)p?["height"];
            info.Children.Add(new TextBlock
            {
                Text = $"{(string?)p?["state"]} · conf {(double?)p?["conf"]:0.00}" + (h is double hh ? $" · height ≈ {hh:0.00} m" : "") + ((bool?)p?["temporal"] == true ? " · temporal" : ""),
                Style = (Style)Application.Current.Resources["SettingDescStyle"],
            });
            Grid.SetColumn(info, 1);
            g.Children.Add(info);
            if (unc)
            {
                var badge = new Border { Background = Status.Warn, CornerRadius = new CornerRadius(4), Padding = new Thickness(6, 2, 6, 2), VerticalAlignment = VerticalAlignment.Center };
                badge.Child = new TextBlock { Text = "crossing", FontSize = 11, Foreground = new SolidColorBrush(Colors.Black) };
                Grid.SetColumn(badge, 2);
                g.Children.Add(badge);
            }
            TrackList.Children.Add(g);
        }
    }

    async void RecBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_loadingRecs || RecBox.SelectedItem is not RecItem r) return;
        try { await App.CallAsync("open_recording", new { path = r.Path, play = true }, refresh: true); } catch (Exception ex) { App.AddLog(ex.Message); }
    }

    async void Browse_Click(object sender, RoutedEventArgs e)
    {
        var p = new FileOpenPicker();
        WinRT.Interop.InitializeWithWindow.Initialize(p, WinRT.Interop.WindowNative.GetWindowHandle(this));
        p.FileTypeFilter.Add(".kjrec");
        var f = await p.PickSingleFileAsync();
        if (f == null) return;
        try { await App.CallAsync("open_recording", new { path = f.Path, play = true }, refresh: true); } catch (Exception ex) { App.AddLog(ex.Message); }
    }

    async void Play_Click(object sender, RoutedEventArgs e)
    {
        try { await App.CallAsync((bool?)App.Stats?["playing"] == true ? "pause" : "play"); } catch { }
    }

    async void Step_Click(object sender, RoutedEventArgs e)
    {
        try { await App.CallAsync("pause"); await App.CallAsync("step"); } catch { }
    }

    async void Start_Click(object sender, RoutedEventArgs e)
    {
        try { await App.CallAsync("seek", new { frame = 0 }); } catch { }
    }

    async void Speed_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (SpeedBox?.SelectedItem is not ComboBoxItem it) return;
        try { await App.CallAsync("set_speed", new { speed = double.Parse((string)it.Tag, System.Globalization.CultureInfo.InvariantCulture) }); } catch { }
    }

    async void Loop_Click(object sender, RoutedEventArgs e)
    {
        try { await App.CallAsync("set_config", new { playback = new { loop = LoopBtn.IsChecked == true } }); } catch { }
    }

    void Options_Click(object sender, RoutedEventArgs e) =>
        Post(new JsonObject { ["type"] = "options", ["cloud"] = CloudBtn.IsChecked == true, ["labels"] = LabelsBtn.IsChecked == true });

    void ResetView_Click(object sender, RoutedEventArgs e) => Post(new JsonObject { ["type"] = "reset" });

    async void Timeline_ValueChanged(object sender, RangeBaseValueChangedEventArgs e)
    {
        if (_settingTimeline) return;
        _seekCts?.Cancel();
        var cts = _seekCts = new CancellationTokenSource();
        try { await Task.Delay(60, cts.Token); } catch { return; }
        try { await App.CallAsync("seek", new { frame = (int)e.NewValue }); } catch { }
    }
}
