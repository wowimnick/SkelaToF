using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;
using Microsoft.UI.Xaml.Shapes;

namespace SkelaToF.Services;

/// <summary>Polls the shared-memory preview while its page is visible and draws depth + skeletons into an Image.
/// A badge in the corner says what the picture comes from (live sensor / recording), taken from the frame itself, so
/// it always matches what is shown; it also shows when the sensor stopped sending frames.</summary>
public sealed class PreviewPresenter
{
    readonly Image _img;
    readonly FrameworkElement? _placeholder;
    readonly Action<PreviewReader.Frame>? _onFrame;
    readonly PreviewReader _reader = new();
    readonly DispatcherQueueTimer _timer;
    PreviewReader.Frame? _frame;
    WriteableBitmap? _bmp;
    uint[] _px = Array.Empty<uint>();
    readonly Border? _badge;
    readonly Ellipse _badgeDot = new() { Width = 8, Height = 8, VerticalAlignment = VerticalAlignment.Center };
    readonly TextBlock _badgeText = new() { FontSize = 12, FontWeight = Microsoft.UI.Text.FontWeights.SemiBold,
                                            Foreground = new SolidColorBrush(Microsoft.UI.Colors.White),
                                            TextTrimming = TextTrimming.CharacterEllipsis, MaxWidth = 420 };
    DateTime _lastNew = DateTime.MinValue;

    static readonly SolidColorBrush LiveRed = new(Windows.UI.Color.FromArgb(255, 235, 64, 52));
    static readonly SolidColorBrush RecBlue = new(Windows.UI.Color.FromArgb(255, 96, 165, 250));
    static readonly SolidColorBrush Amber = new(Windows.UI.Color.FromArgb(255, 214, 153, 34));

    public PreviewPresenter(FrameworkElement page, Image img, FrameworkElement? placeholder = null,
                            Action<PreviewReader.Frame>? onFrame = null, int fps = 20)
    {
        _img = img; _placeholder = placeholder; _onFrame = onFrame;
        if (img.Parent is Grid g)
        {
            var row = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
            row.Children.Add(_badgeDot);
            row.Children.Add(_badgeText);
            _badge = new Border
            {
                Child = row, Padding = new Thickness(10, 5, 12, 5), CornerRadius = new CornerRadius(4), Margin = new Thickness(10),
                Background = new SolidColorBrush(Windows.UI.Color.FromArgb(170, 0, 0, 0)),
                HorizontalAlignment = HorizontalAlignment.Left, VerticalAlignment = VerticalAlignment.Top,
                Visibility = Visibility.Collapsed,
            };
            g.Children.Add(_badge);
        }
        _timer = page.DispatcherQueue.CreateTimer();
        _timer.Interval = TimeSpan.FromMilliseconds(1000.0 / fps);
        _timer.Tick += (_, _) => Tick();
        page.Loaded += (_, _) => _timer.Start();
        page.Unloaded += (_, _) => { _timer.Stop(); _reader.Reset(); };
    }

    void Tick()
    {
        var f = _reader.TryRead(_frame, wantIr: false);
        if (f == null) { UpdateBadge(); return; }
        _frame = f;
        _lastNew = DateTime.UtcNow;
        if (_bmp == null || _bmp.PixelWidth != f.W || _bmp.PixelHeight != f.H)
        {
            _bmp = new WriteableBitmap(f.W, f.H);
            _px = new uint[f.W * f.H];
            _img.Source = _bmp;
        }
        Render.Depth(f.Depth, _px);
        Render.Skeletons(_px, f.W, f.H, f.Meta);
        Render.Blit(_bmp, _px);
        if (_placeholder != null) _placeholder.Visibility = Visibility.Collapsed;
        UpdateBadge();
        _onFrame?.Invoke(f);
    }

    void UpdateBadge()
    {
        if (_badge == null || _frame?.Meta == null) return;
        var kind = (string?)_frame.Meta["source_kind"];
        var name = (string?)_frame.Meta["source_name"] ?? "";
        var src = App.State?["source"];
        bool stale = (DateTime.UtcNow - _lastNew).TotalSeconds > 1.5;
        bool lost = (bool?)App.State?["sensor_lost"] == true;
        // the source in use changed but no frame from it yet: say so instead of labelling the old picture
        bool switching = src != null && (string?)src["kind"] != kind;
        if (switching)
        {
            _badgeDot.Fill = Amber;
            _badgeText.Text = (string?)src!["kind"] == "live" ? "Switching to the live sensor…" : "Switching to the recording…";
            _img.Opacity = 0.35;
        }
        else if (kind == "live")
        {
            _badgeDot.Fill = LiveRed;
            _badgeText.Text = lost ? "SENSOR DISCONNECTED  ·  reconnecting…" : stale ? "LIVE  ·  waiting for frames" : $"LIVE  ·  Sensor {name}";
            _img.Opacity = lost || stale ? 0.35 : 1.0;
        }
        else
        {
            _badgeDot.Fill = RecBlue;
            bool playing = (bool?)App.Stats?["playing"] == true;
            _badgeText.Text = $"RECORDING{(playing ? "" : " (paused)")}  ·  {name}";
            _img.Opacity = 1.0;
        }
        _badge.Visibility = Visibility.Visible;
    }
}
