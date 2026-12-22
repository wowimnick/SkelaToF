using System.Text.Json.Nodes;
using SkelaToF.Services;
using Microsoft.UI;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Input;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;
using Microsoft.UI.Xaml.Shapes;
using Windows.Foundation;
using Windows.UI;

namespace SkelaToF.Controls;

/// <summary>Live calibration guides: the sensor image with the detected floor, axes and play area drawn in, and a
/// top-down floor map with the camera, its field of view, the play area and the players. The play area can be dragged
/// in both: inside = move, edge = move that edge, corner = move both edges.</summary>
public sealed partial class CalibrationView : UserControl
{
    readonly PreviewReader _reader = new();
    readonly DispatcherQueueTimer _timer;
    PreviewReader.Frame? _frame;
    WriteableBitmap? _bmp;
    uint[] _px = Array.Empty<uint>();

    static readonly Color Floor = Color.FromArgb(255, 46, 158, 91), Fwd = Color.FromArgb(255, 76, 157, 255),
        Right = Color.FromArgb(255, 255, 90, 90), Area = Color.FromArgb(255, 255, 200, 61), GridC = Color.FromArgb(40, 255, 255, 255);

    // ---- play area in the base floor frame (x right, z forward, metres): left, right, near, far
    record struct Rect4(double L, double R, double N, double F);
    [Flags] enum Edge { None = 0, L = 1, R = 2, N = 4, F = 8, Move = 16 }
    Rect4? _local;          // area being dragged (shown instead of the engine's until the engine has caught up)
    DateTime _localUntil;   // keep showing the local copy briefly after release (engine round trip)
    Edge _edge;
    (double x, double z) _start;
    Rect4 _startRect;
    bool _dragMap;
    DateTime _lastSend;
    // map transform (frozen while dragging so the view does not rescale under the pointer)
    double _mx0, _mz0, _ms = 1, _mox, _moz, _mH;

    public CalibrationView()
    {
        InitializeComponent();
        _timer = DispatcherQueue.CreateTimer();
        _timer.Interval = TimeSpan.FromMilliseconds(66);
        _timer.Tick += (_, _) => Safe(Tick);
        Loaded += (_, _) => _timer.Start();
        Unloaded += (_, _) => { _timer.Stop(); _reader.Reset(); };
    }

    static uint U(Color c) => 0xFF000000u | ((uint)c.R << 16) | ((uint)c.G << 8) | c.B;

    bool Dragging => _edge != Edge.None;

    void Tick()
    {
        var f = _reader.TryRead(_frame, wantIr: false);
        if (f == null) { if (Dragging && _frame != null) Redraw(_frame); return; }
        _frame = f;
        Redraw(f);
    }

    void Redraw(PreviewReader.Frame f)
    {
        if (_bmp == null || _bmp.PixelWidth != f.W)
        {
            _bmp = new WriteableBitmap(f.W, f.H);
            _px = new uint[f.W * f.H];
            CamImage.Source = _bmp;
        }
        var m = f.Meta;
        if (_local != null && !Dragging && DateTime.UtcNow > _localUntil) _local = null;
        Render.Depth(f.Depth, _px);
        Render.FloorTint(f.Depth, _px, f.W, f.H, m);
        bool areaOn = (bool?)m?["area"]?["enabled"] == true;
        var uv = _local is { } r ? AreaUv(m, r) : m?["area"]?["uv"] as JsonArray;
        Render.Polyline(_px, f.W, f.H, uv, areaOn ? U(Area) : 0xFF9A9A9A, areaOn ? 3f : 2f, dashed: !areaOn);
        // corner handles: shows the area can be dragged
        if (CurRect(m) is { } cr)
            foreach (var c in Corners(cr))
                if (ToUv(m, c) is { } p) { Render.Disc(_px, f.W, f.H, (float)p.X, (float)p.Y, 5f, 0xFFFFFFFF); Render.Disc(_px, f.W, f.H, (float)p.X, (float)p.Y, 3.5f, areaOn ? U(Area) : 0xFF9A9A9A); }
        Render.Arrow(_px, f.W, f.H, m?["axis_x_uv"] as JsonArray, U(Right));
        Render.Arrow(_px, f.W, f.H, m?["axis_z_uv"] as JsonArray, U(Fwd));
        Render.Skeletons(_px, f.W, f.H, m, 2f);
        Render.Blit(_bmp, _px);
        NoFrames.Visibility = Visibility.Collapsed;
        DrawMap(m);
    }

    // ---- frames: base floor frame <-> output frame / virtual camera image
    static double[][]? Mat(JsonNode? m, string key) =>
        m?[key] is JsonArray a && a.Count == 4 ? a.Select(r => ((JsonArray)r!).Select(v => (double)v!).ToArray()).ToArray() : null;

    Rect4? CurRect(JsonNode? m)
    {
        if (_local is { } r) return r;
        var b = m?["area"]?["base"];
        if (b == null) return null;
        double cx = (double?)b["center_x"] ?? 0, hw = (double?)b["half_width"] ?? 3;
        return new Rect4(cx - hw, cx + hw, (double?)b["min_z"] ?? 0.8, (double?)b["max_z"] ?? 5.5);
    }

    static (double x, double z)[] Corners(Rect4 r) => new[] { (r.L, r.N), (r.R, r.N), (r.R, r.F), (r.L, r.F) };

    /// <summary>base floor point -> output frame (x, z) for the map; o2b = [R rows..., t]: b = R o + t</summary>
    static (double x, double z) BaseToOut(JsonNode? m, (double x, double z) b)
    {
        var M = Mat(m, "o2b");
        if (M == null) return b;
        double[] d = { b.x - M[3][0], 0 - M[3][1], b.z - M[3][2] };
        // o = R^T d
        return (M[0][0] * d[0] + M[1][0] * d[1] + M[2][0] * d[2], M[0][2] * d[0] + M[1][2] * d[1] + M[2][2] * d[2]);
    }

    static (double x, double z) OutToBase(JsonNode? m, (double x, double z) o, double y)
    {
        var M = Mat(m, "o2b");
        if (M == null) return o;
        double[] v = { o.x, y, o.z };
        return (M[0][0] * v[0] + M[0][1] * v[1] + M[0][2] * v[2] + M[3][0], M[2][0] * v[0] + M[2][1] * v[1] + M[2][2] * v[2] + M[3][2]);
    }

    /// <summary>base floor point -> model image pixel (null when behind the camera); v2b: b = Vb v + t</summary>
    static Point? ToUv(JsonNode? m, (double x, double z) b)
    {
        var M = Mat(m, "v2b");
        var K = m?["intr"] as JsonArray;
        if (M == null || K == null) return null;
        double[] d = { b.x - M[3][0], 0 - M[3][1], b.z - M[3][2] };
        double vx = M[0][0] * d[0] + M[1][0] * d[1] + M[2][0] * d[2];
        double vy = M[0][1] * d[0] + M[1][1] * d[1] + M[2][1] * d[2];
        double vz = M[0][2] * d[0] + M[1][2] * d[1] + M[2][2] * d[2];
        if (vz < 0.25) return null;
        return new Point((double)K[0]! * vx / vz + (double)K[2]!, (double)K[1]! * vy / vz + (double)K[3]!);
    }

    /// <summary>model image pixel -> base floor point (ray hits the floor), or null above the horizon</summary>
    static (double x, double z)? FromUv(JsonNode? m, Point p)
    {
        var M = Mat(m, "v2b");
        var K = m?["intr"] as JsonArray;
        if (M == null || K == null) return null;
        double rx = (p.X - (double)K[2]!) / (double)K[0]!, ry = (p.Y - (double)K[3]!) / (double)K[1]!, rz = 1;
        double by = M[1][0] * rx + M[1][1] * ry + M[1][2] * rz;   // y of the ray direction in the base frame
        if (by > -1e-4) return null;                               // ray does not go down to the floor
        double t = -M[3][1] / by;
        if (t <= 0 || t > 30) return null;
        return (M[0][0] * rx * t + M[0][1] * ry * t + M[0][2] * rz * t + M[3][0], M[2][0] * rx * t + M[2][1] * ry * t + M[2][2] * rz * t + M[3][2]);
    }

    static JsonArray AreaUv(JsonNode? m, Rect4 r)
    {
        var c = Corners(r);
        var a = new JsonArray();
        for (int e = 0; e < 4; e++)
            for (int i = 0; i <= 24; i++)
            {
                var p0 = c[e]; var p1 = c[(e + 1) % 4];
                double t = i / 24.0;
                var q = ToUv(m, (p0.x + (p1.x - p0.x) * t, p0.z + (p1.z - p0.z) * t));
                a.Add(q is { } v ? new JsonArray((float)v.X, (float)v.Y) : null);  // float: Render reads them as float
            }
        return a;
    }

    // ---- screen mapping for the two surfaces
    Point? CamScreen(JsonNode? m, (double x, double z) b)
    {
        if (ToUv(m, b) is not { } p || _frame == null) return null;
        var (s, ox, oy) = CamFit();
        return new Point(ox + p.X * s, oy + p.Y * s);
    }

    (double s, double ox, double oy) CamFit()
    {
        double aw = CamHost.ActualWidth, ah = CamHost.ActualHeight;
        int w = _frame?.W ?? 640, h = _frame?.H ?? 576;
        double s = Math.Min(aw / w, ah / h);
        return (s, (aw - w * s) / 2, (ah - h * s) / 2);
    }

    Point MapScreen(JsonNode? m, (double x, double z) b)
    {
        var o = BaseToOut(m, b);
        return new Point(_mox + (o.x - _mx0) * _ms, _mH - (_moz + (o.z - _mz0) * _ms));
    }

    (double x, double z)? FromScreen(JsonNode? m, Point p, bool map)
    {
        if (map)
        {
            var o = (_mx0 + (p.X - _mox) / _ms, _mz0 + (_mH - p.Y - _moz) / _ms);
            return OutToBase(m, o, (double?)m?["floor_y"] ?? 0);
        }
        var (s, ox, oy) = CamFit();
        return FromUv(m, new Point((p.X - ox) / s, (p.Y - oy) / s));
    }

    Edge HitTest(JsonNode? m, Point p, bool map)
    {
        if (CurRect(m) is not { } r) return Edge.None;
        Point? S((double x, double z) b) => map ? MapScreen(m, b) : CamScreen(m, b);
        var c = Corners(r);
        Edge[] cornerEdges = { Edge.L | Edge.N, Edge.R | Edge.N, Edge.R | Edge.F, Edge.L | Edge.F };
        for (int i = 0; i < 4; i++)
            if (S(c[i]) is { } q && Dist(p, q) < 13) return cornerEdges[i];
        Edge[] sideEdges = { Edge.N, Edge.R, Edge.F, Edge.L };  // c0->c1 near, c1->c2 right, c2->c3 far, c3->c0 left
        double best = 10; Edge hit = Edge.None;
        for (int e = 0; e < 4; e++)
        {
            Point? prev = null;
            for (int i = 0; i <= 24; i++)
            {
                var p0 = c[e]; var p1 = c[(e + 1) % 4]; double t = i / 24.0;
                var q = S((p0.x + (p1.x - p0.x) * t, p0.z + (p1.z - p0.z) * t));
                if (q is { } qq && prev is { } pp) { var d = SegDist(p, pp, qq); if (d < best) { best = d; hit = sideEdges[e]; } }
                prev = q;
            }
        }
        if (hit != Edge.None) return hit;
        if (FromScreen(m, p, map) is { } b && b.x > r.L && b.x < r.R && b.z > r.N && b.z < r.F) return Edge.Move;
        return Edge.None;
    }

    static double Dist(Point a, Point b) => Math.Sqrt((a.X - b.X) * (a.X - b.X) + (a.Y - b.Y) * (a.Y - b.Y));

    static double SegDist(Point p, Point a, Point b)
    {
        double dx = b.X - a.X, dy = b.Y - a.Y, l2 = dx * dx + dy * dy;
        double t = l2 < 1e-9 ? 0 : Math.Clamp(((p.X - a.X) * dx + (p.Y - a.Y) * dy) / l2, 0, 1);
        return Dist(p, new Point(a.X + t * dx, a.Y + t * dy));
    }

    // ---- pointer handling (both surfaces)
    void Cam_Pressed(object sender, PointerRoutedEventArgs e) => Safe(() => Press(e, false));
    void Map_Pressed(object sender, PointerRoutedEventArgs e) => Safe(() => Press(e, true));
    void Cam_Moved(object sender, PointerRoutedEventArgs e) => Safe(() => Move(e, false));
    void Map_Moved(object sender, PointerRoutedEventArgs e) => Safe(() => Move(e, true));
    void Surface_Released(object sender, PointerRoutedEventArgs e) => Safe(() => Release((UIElement)sender, e));

    static void Safe(Action a)
    {
        try { a(); } catch (Exception ex) { App.AddLog("calibration view drag error: " + ex); }
    }

    UIElement Surface(bool map) => map ? Map : CamHost;

    void Press(PointerRoutedEventArgs e, bool map)
    {
        var m = _frame?.Meta;
        var p = e.GetCurrentPoint(Surface(map)).Position;
        var hit = HitTest(m, p, map);
        if (hit == Edge.None || CurRect(m) is not { } r || FromScreen(m, p, map) is not { } b) return;
        _edge = hit; _dragMap = map; _start = b; _startRect = r; _local = r;
        Surface(map).CapturePointer(e.Pointer);
        e.Handled = true;
    }

    void Move(PointerRoutedEventArgs e, bool map)
    {
        var m = _frame?.Meta;
        var p = e.GetCurrentPoint(Surface(map)).Position;
        if (!Dragging)
        {
            var hit = HitTest(m, p, map);
            ProtectedCursor = InputSystemCursor.Create(hit switch
            {
                Edge.None => InputSystemCursorShape.Arrow,
                Edge.Move => InputSystemCursorShape.SizeAll,
                Edge.L or Edge.R when map => InputSystemCursorShape.SizeWestEast,
                Edge.N or Edge.F when map => InputSystemCursorShape.SizeNorthSouth,
                _ => InputSystemCursorShape.Hand,
            });
            return;
        }
        if (map != _dragMap || FromScreen(m, p, map) is not { } b) return;
        double dx = b.x - _start.x, dz = b.z - _start.z;
        var r = _startRect;
        double L = r.L, R = r.R, N = r.N, F = r.F;
        if (_edge == Edge.Move) { L += dx; R += dx; N += dz; F += dz; }
        if (_edge.HasFlag(Edge.L)) L = Math.Min(r.L + dx, R - 0.6);
        if (_edge.HasFlag(Edge.R)) R = Math.Max(r.R + dx, L + 0.6);
        if (_edge.HasFlag(Edge.N)) N = Math.Min(r.N + dz, F - 0.5);
        if (_edge.HasFlag(Edge.F)) F = Math.Max(r.F + dz, N + 0.5);
        static double Snap(double v) => Math.Round(v / 0.05) * 0.05;
        double shiftN = Math.Max(0, -N);  // nothing behind the sensor
        _local = new Rect4(Snap(Math.Max(L, -8)), Snap(Math.Min(R, 8)), Snap(N + shiftN), Snap(Math.Min(F + (_edge == Edge.Move ? shiftN : 0), 10)));
        if (_frame != null) Redraw(_frame);
        if ((DateTime.UtcNow - _lastSend).TotalMilliseconds > 90) _ = Send();
        e.Handled = true;
    }

    void Release(UIElement surface, PointerRoutedEventArgs e)
    {
        if (!Dragging) return;
        _edge = Edge.None;  // first: releasing the capture raises PointerCaptureLost, which comes back here
        surface.ReleasePointerCapture(e.Pointer);
        _localUntil = DateTime.UtcNow.AddMilliseconds(600);
        _ = Send();
        e.Handled = true;
    }

    async Task Send()
    {
        if (_local is not { } r) return;
        _lastSend = DateTime.UtcNow;
        try
        {
            await App.CallAsync("set_config", new
            {
                calibration = new { play_area = new { center_x = Math.Round((r.L + r.R) / 2, 3), half_width = Math.Round((r.R - r.L) / 2, 3), min_z = Math.Round(r.N, 3), max_z = Math.Round(r.F, 3) } },
            });
        }
        catch { }
    }

    // ---- top-down map
    void Map_SizeChanged(object sender, SizeChangedEventArgs e) => DrawMap(_frame?.Meta);

    void DrawMap(JsonNode? m)
    {
        Map.Children.Clear();
        if (m == null) return;
        double W = Map.ActualWidth, H = Map.ActualHeight;
        if (W < 10 || H < 10) return;
        static (double x, double z) XZ(JsonNode? a) => a is JsonArray v ? ((double)v[0]!, (double)v[2]!) : (0, 0);
        var cam = XZ(m["cam_pos"]);
        var fwd = XZ(m["cam_fwd"]);
        double fl = Math.Sqrt(fwd.x * fwd.x + fwd.z * fwd.z);
        if (fl < 1e-6) { fwd = (0, 1); fl = 1; }
        fwd = (fwd.x / fl, fwd.z / fl);
        double half = ((double?)m["hfov_deg"] ?? 65) / 2 * Math.PI / 180, reach = 6.0;
        (double, double) Rot((double x, double z) v, double a) => (v.x * Math.Cos(a) - v.z * Math.Sin(a), v.x * Math.Sin(a) + v.z * Math.Cos(a));
        var l = Rot(fwd, half); var r = Rot(fwd, -half);
        var fovL = (cam.x + l.Item1 * reach, cam.z + l.Item2 * reach);
        var fovR = (cam.x + r.Item1 * reach, cam.z + r.Item2 * reach);
        var area = CurRect(m) is { } rect ? Corners(rect).Select(c => BaseToOut(m, c)).ToList()
                                          : (m["area"]?["w"] as JsonArray)?.Select(XZ).ToList() ?? new();
        var people = (m["people"] as JsonArray)?.Select(p =>
        {
            var j = p?["j3"] as JsonArray;
            var a = XZ(j?[9]); var b = XZ(j?[10]);
            return (x: (a.x + b.x) / 2, z: (a.z + b.z) / 2, slot: (int?)p?["slot"], id: (int?)p?["id"]);
        }).ToList() ?? new();
        if (!Dragging)  // fit everything (frozen while dragging)
        {
            var pts = new List<(double x, double z)> { cam, (0, 0), fovL, fovR };
            pts.AddRange(area);
            pts.AddRange(people.Select(p => (p.x, p.z)));
            double x0 = pts.Min(p => p.x) - 0.4, x1 = pts.Max(p => p.x) + 0.4, z0 = pts.Min(p => p.z) - 0.4, z1 = pts.Max(p => p.z) + 0.4;
            _ms = Math.Min((W - 20) / (x1 - x0), (H - 20) / (z1 - z0));
            _mox = (W - (x1 - x0) * _ms) / 2; _moz = (H - (z1 - z0) * _ms) / 2;
            _mx0 = x0; _mz0 = z0;
        }
        _mH = H;
        Point P((double x, double z) v) => new(_mox + (v.x - _mx0) * _ms, H - (_moz + (v.z - _mz0) * _ms));  // forward = up
        double gx0 = _mx0, gz0 = _mz0, gx1 = _mx0 + (W - 2 * _mox) / _ms, gz1 = _mz0 + (H - 2 * _moz) / _ms;
        // 1 m grid
        for (double gx = Math.Ceiling(gx0); gx <= gx1; gx++) Add(new Line { X1 = P((gx, gz0)).X, Y1 = P((gx, gz0)).Y, X2 = P((gx, gz1)).X, Y2 = P((gx, gz1)).Y, Stroke = new SolidColorBrush(GridC), StrokeThickness = 1 });
        for (double gz = Math.Ceiling(gz0); gz <= gz1; gz++) Add(new Line { X1 = P((gx0, gz)).X, Y1 = P((gx0, gz)).Y, X2 = P((gx1, gz)).X, Y2 = P((gx1, gz)).Y, Stroke = new SolidColorBrush(GridC), StrokeThickness = 1 });
        // field of view
        var wedge = new Polygon { Fill = new SolidColorBrush(Color.FromArgb(34, 120, 170, 255)), Stroke = new SolidColorBrush(Color.FromArgb(90, 120, 170, 255)), StrokeThickness = 1 };
        wedge.Points.Add(P(cam)); wedge.Points.Add(P(fovL)); wedge.Points.Add(P(fovR));
        Add(wedge);
        // play area (draggable: corner handles)
        if (area.Count >= 4)
        {
            bool on = (bool?)m["area"]?["enabled"] == true;
            var col = on ? Area : Color.FromArgb(160, 160, 160, 160);
            var poly = new Polygon
            {
                Fill = new SolidColorBrush(on ? Color.FromArgb(46, 255, 200, 61) : Color.FromArgb(18, 255, 255, 255)),
                Stroke = new SolidColorBrush(col), StrokeThickness = 2,
            };
            if (!on) poly.StrokeDashArray = new DoubleCollection { 4, 3 };
            foreach (var a in area) poly.Points.Add(P(a));
            Add(poly);
            foreach (var a in area)
            {
                var q = P(a);
                var h = new Rectangle { Width = 9, Height = 9, Fill = new SolidColorBrush(Colors.White), Stroke = new SolidColorBrush(col), StrokeThickness = 2 };
                Canvas.SetLeft(h, q.X - 4.5); Canvas.SetTop(h, q.Y - 4.5);
                Add(h);
            }
            if (CurRect(m) is { } rr)
                Label(P(area[2]), $"{(on ? "Play area" : "Play area (off)")}  {rr.R - rr.L:0.0} × {rr.F - rr.N:0.0} m", on ? Area : Color.FromArgb(200, 170, 170, 170), -4, -18);
        }
        // axes at the origin
        AxisArrow(P((0, 0)), P((1, 0)), Right, "X");
        AxisArrow(P((0, 0)), P((0, 1)), Fwd, "Forward");
        // camera
        var c = P(cam);
        var tip = P((cam.x + fwd.x * 0.35, cam.z + fwd.z * 0.35));
        var body = new Polygon { Fill = new SolidColorBrush(Color.FromArgb(255, 230, 230, 235)) };
        double ang = Math.Atan2(tip.Y - c.Y, tip.X - c.X);
        foreach (var (dx, dy) in new[] { (-6.0, -9.0), (10.0, -6.0), (10.0, 6.0), (-6.0, 9.0) })
            body.Points.Add(new Point(c.X + dx * Math.Cos(ang) - dy * Math.Sin(ang), c.Y + dx * Math.Sin(ang) + dy * Math.Cos(ang)));
        Add(body);
        Label(c, "Sensor", Colors.White, 10, 6);
        // players
        foreach (var p in people)
        {
            var q = P((p.x, p.z));
            var e = new Ellipse { Width = 14, Height = 14, Fill = new SolidColorBrush(Render.SlotColor(p.slot)), Stroke = new SolidColorBrush(Colors.White), StrokeThickness = 1.5 };
            Canvas.SetLeft(e, q.X - 7); Canvas.SetTop(e, q.Y - 7);
            Add(e);
            Label(q, $"P{p.slot}", Colors.White, 9, -8);
        }
    }

    void AxisArrow(Point a, Point b, Color col, string text)
    {
        var br = new SolidColorBrush(col);
        Add(new Line { X1 = a.X, Y1 = a.Y, X2 = b.X, Y2 = b.Y, Stroke = br, StrokeThickness = 3 });
        double ang = Math.Atan2(b.Y - a.Y, b.X - a.X);
        var head = new Polygon { Fill = br };
        head.Points.Add(b);
        head.Points.Add(new Point(b.X - 10 * Math.Cos(ang - 0.45), b.Y - 10 * Math.Sin(ang - 0.45)));
        head.Points.Add(new Point(b.X - 10 * Math.Cos(ang + 0.45), b.Y - 10 * Math.Sin(ang + 0.45)));
        Add(head);
        Label(b, text, col, 6, -18);
    }

    void Label(Point at, string text, Color col, double dx, double dy)
    {
        var t = new TextBlock { Text = text, FontSize = 11, Foreground = new SolidColorBrush(col), IsHitTestVisible = false };
        Canvas.SetLeft(t, at.X + dx); Canvas.SetTop(t, at.Y + dy);
        Add(t);
    }

    void Add(UIElement e) { e.IsHitTestVisible = false; Map.Children.Add(e); }
}
