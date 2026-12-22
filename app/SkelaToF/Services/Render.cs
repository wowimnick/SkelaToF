using System.Runtime.InteropServices.WindowsRuntime;
using System.Text.Json.Nodes;
using Microsoft.UI.Xaml.Media.Imaging;
using Windows.UI;

namespace SkelaToF.Services;

/// <summary>CPU rendering of the preview images: depth / IR colouring and the 2D skeleton overlay (BGRA8).</summary>
public static class Render
{
    public static readonly Color[] SlotColors =
    {
        Color.FromArgb(255, 76, 194, 255), Color.FromArgb(255, 255, 140, 66), Color.FromArgb(255, 108, 203, 95),
        Color.FromArgb(255, 232, 93, 154), Color.FromArgb(255, 183, 140, 255), Color.FromArgb(255, 255, 210, 63),
        Color.FromArgb(255, 160, 160, 160),
    };

    public static Color SlotColor(int? slot) => slot is int s && s >= 1 ? SlotColors[(s - 1) % 6] : SlotColors[6];

    public static readonly int[,] Bones =
    {
        { 29, 0 }, { 5, 6 }, { 5, 7 }, { 7, 22 }, { 6, 8 }, { 8, 21 }, { 5, 9 }, { 6, 10 }, { 9, 10 }, { 9, 11 },
        { 11, 13 }, { 10, 12 }, { 12, 14 }, { 13, 17 }, { 13, 15 }, { 14, 20 }, { 14, 18 }, { 29, 5 }, { 29, 6 },
    };

    static uint[]? _depthLut;
    static int _lutMin, _lutMax;

    static uint Pack(double r, double g, double b) =>
        0xFF000000u | ((uint)Math.Clamp(r * 255, 0, 255) << 16) | ((uint)Math.Clamp(g * 255, 0, 255) << 8) | (uint)Math.Clamp(b * 255, 0, 255);

    /// <summary>Turbo-like colour map, near = warm, far = cool.</summary>
    static uint Turbo(double t)
    {
        t = Math.Clamp(t, 0, 1);
        double r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
        double g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
        double b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
        return Pack(r, g, b);
    }

    public static void Depth(ushort[] d, uint[] dst, int minMm = 500, int maxMm = 6000)
    {
        if (_depthLut == null || _lutMin != minMm || _lutMax != maxMm)
        {
            var lut = new uint[65536];
            lut[0] = 0xFF141418;
            for (int i = 1; i < 65536; i++)
            {
                double t = (i - minMm) / (double)(maxMm - minMm);
                lut[i] = t < 0 || t > 1 ? 0xFF141418 : Turbo(1 - t * 0.92);
            }
            _depthLut = lut; _lutMin = minMm; _lutMax = maxMm;
        }
        var L = _depthLut;
        for (int i = 0; i < d.Length; i++) dst[i] = L[d[i]];
    }

    public static void Ir(ushort[] ir, uint[] dst)
    {
        // scale by a robust high value (sampled 99th percentile), gamma 0.5 like the Azure Kinect viewer
        var s = new List<ushort>(4096);
        for (int i = 0; i < ir.Length; i += 61) s.Add(ir[i]);
        s.Sort();
        double hi = Math.Max(50.0, (double)s[(int)(s.Count * 0.99)]);
        for (int i = 0; i < ir.Length; i++)
        {
            double v = Math.Sqrt(Math.Min(1.0, ir[i] / hi));
            uint g = (uint)(v * 255);
            dst[i] = 0xFF000000u | (g << 16) | (g << 8) | g;
        }
    }

    public static void Skeletons(uint[] dst, int w, int h, JsonNode? meta, float thick = 2.2f)
    {
        if (meta?["people"] is not JsonArray people) return;
        foreach (var p in people)
        {
            if (p?["j2"] is not JsonArray j2) continue;
            var c = SlotColor((int?)p["slot"]);
            uint col = 0xFF000000u | ((uint)c.R << 16) | ((uint)c.G << 8) | c.B;
            var pts = new (float x, float y)[j2.Count];
            for (int i = 0; i < j2.Count; i++) pts[i] = ((float)j2[i]![0]!, (float)j2[i]![1]!);
            for (int b = 0; b < Bones.GetLength(0); b++)
            {
                var (x0, y0) = pts[Bones[b, 0]];
                var (x1, y1) = pts[Bones[b, 1]];
                Line(dst, w, h, x0, y0, x1, y1, thick, col);
            }
            foreach (var (x, y) in pts) Disc(dst, w, h, x, y, thick + 1.2f, 0xFFFFFFFF);
        }
    }

    static void Line(uint[] dst, int w, int h, float x0, float y0, float x1, float y1, float r, uint col)
    {
        float len = MathF.Sqrt((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0));
        int n = Math.Max(1, (int)(len / 1.0f));
        if (n > 4000) return;
        for (int i = 0; i <= n; i++)
        {
            float t = i / (float)n;
            Disc(dst, w, h, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r, col);
        }
    }

    public static void Disc(uint[] dst, int w, int h, float cx, float cy, float r, uint col)
    {
        int x0 = (int)MathF.Floor(cx - r), x1 = (int)MathF.Ceiling(cx + r);
        int y0 = (int)MathF.Floor(cy - r), y1 = (int)MathF.Ceiling(cy + r);
        float r2 = r * r;
        for (int y = Math.Max(0, y0); y <= Math.Min(h - 1, y1); y++)
            for (int x = Math.Max(0, x0); x <= Math.Min(w - 1, x1); x++)
                if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= r2) dst[y * w + x] = col;
    }

    const float FX = 504f, FY = 504f, CX = 320f, CY = 330f;

    /// <summary>Tints depth pixels that lie on the detected floor plane (virtual-camera plane n.p + d = 0).</summary>
    public static void FloorTint(ushort[] d, uint[] dst, int w, int h, JsonNode? meta)
    {
        if (meta?["floor_v"] is not JsonArray f || f.Count < 4) return;
        float nx = (float)f[0]!, ny = (float)f[1]!, nz = (float)f[2]!, nd = (float)f[3]!;
        for (int v = 0; v < h; v++)
        {
            float ry = (v - CY) / FY;
            for (int u = 0; u < w; u++)
            {
                int i = v * w + u;
                if (d[i] == 0) continue;
                float z = d[i] * 0.001f;
                float dist = nx * (u - CX) / FX * z + ny * ry * z + nz * z + nd;
                if (MathF.Abs(dist) < 0.04f)
                {
                    uint c = dst[i];
                    uint r = ((c >> 16) & 255) / 3, g = (((c >> 8) & 255) / 3) + 120, b = (c & 255) / 3 + 40;
                    dst[i] = 0xFF000000u | (r << 16) | (Math.Min(255u, g) << 8) | b;
                }
            }
        }
    }

    /// <summary>Polyline through image points (null = gap / behind the camera).</summary>
    public static void Polyline(uint[] dst, int w, int h, JsonArray? pts, uint col, float thick = 2f, bool dashed = false)
    {
        if (pts == null) return;
        (float x, float y)? prev = null;
        int k = 0;
        foreach (var p in pts)
        {
            if (p is not JsonArray a) { prev = null; continue; }
            var cur = ((float)a[0]!, (float)a[1]!);
            if (prev is { } q && (!dashed || (k++ / 3) % 2 == 0)) Line(dst, w, h, q.x, q.y, cur.Item1, cur.Item2, thick, col);
            prev = cur;
        }
    }

    /// <summary>Axis arrow from the first to the last visible point, with an arrow head.</summary>
    public static void Arrow(uint[] dst, int w, int h, JsonArray? pts, uint col)
    {
        if (pts == null) return;
        var vis = pts.OfType<JsonArray>().Select(a => ((float)a[0]!, (float)a[1]!)).ToList();
        if (vis.Count < 2) return;
        Polyline(dst, w, h, pts, col, 3f);
        var (x1, y1) = vis[^1];
        var (x0, y0) = vis[Math.Max(0, vis.Count - 3)];
        float dx = x1 - x0, dy = y1 - y0, L = MathF.Sqrt(dx * dx + dy * dy);
        if (L < 1e-3f) return;
        dx /= L; dy /= L;
        float s = 14f;
        Line(dst, w, h, x1, y1, x1 - s * (dx * 0.87f - dy * 0.5f), y1 - s * (dy * 0.87f + dx * 0.5f), 3f, col);
        Line(dst, w, h, x1, y1, x1 - s * (dx * 0.87f + dy * 0.5f), y1 - s * (dy * 0.87f - dx * 0.5f), 3f, col);
    }

    public static void Blit(WriteableBitmap bmp, uint[] px)
    {
        using var s = bmp.PixelBuffer.AsStream();
        var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(px.AsSpan());
        s.Write(bytes);
        bmp.Invalidate();
    }
}
