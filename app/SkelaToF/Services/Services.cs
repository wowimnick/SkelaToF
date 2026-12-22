using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO.MemoryMappedFiles;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace SkelaToF.Services;

/// <summary>UI preferences, %LOCALAPPDATA%\KJT\ui.json (unpackaged app: no ApplicationData).</summary>
public sealed class AppSettings
{
    static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "KJT");
    static readonly string FilePath = Path.Combine(Dir, "ui.json");

    public string Theme { get; set; } = "Default";
    public string PythonPath { get; set; } = DefaultPythonPath();
    public string EnginePath { get; set; } = DefaultEnginePath();
    public bool AutoStartEngine { get; set; } = true;
    public bool CloseToTray { get; set; } = true;   // closing the window keeps tracking, from the tray icon
    public int ControlPort { get; set; } = 47800;

    // installed layout: <app>\runtime\python.exe (bundled Python + CUDA / TensorRT runtime) and <app>\engine
    static readonly string BundledPython = Path.Combine(AppContext.BaseDirectory, "runtime", "python.exe");
    static readonly string BundledEngine = Path.Combine(AppContext.BaseDirectory, "engine", "kjt_engine.py");
    public static bool IsInstalled => File.Exists(BundledPython) && File.Exists(BundledEngine);

    static string DefaultPythonPath() =>
        File.Exists(BundledPython) ? BundledPython : Environment.GetEnvironmentVariable("KJT_PYTHON") ?? "python.exe";  // dev

    static string DefaultEnginePath()
    {
        // app\SkelaToF\bin\x64\...\ -> engine\kjt_engine.py (dev layout); next to the exe when deployed
        var d = new DirectoryInfo(AppContext.BaseDirectory);
        for (var p = d; p != null; p = p.Parent)
        {
            var c = Path.Combine(p.FullName, "engine", "kjt_engine.py");
            if (File.Exists(c)) return c;
        }
        return Path.Combine(AppContext.BaseDirectory, "engine", "kjt_engine.py");
    }

    public static AppSettings Load()
    {
        try
        {
            var s = File.Exists(FilePath) ? JsonSerializer.Deserialize<AppSettings>(File.ReadAllText(FilePath)) ?? new() : new();
            if (IsInstalled)  // an installed copy always runs its own engine, whatever an older ui.json says
            {
                s.PythonPath = BundledPython;
                s.EnginePath = BundledEngine;
            }
            return s;
        }
        catch { }
        return new();
    }

    public void Save()
    {
        Directory.CreateDirectory(Dir);
        File.WriteAllText(FilePath, JsonSerializer.Serialize(this, new JsonSerializerOptions { WriteIndented = true }));
    }
}

/// <summary>JSON-lines client for the engine's control port; reconnects on its own.</summary>
public sealed class EngineClient
{
    TcpClient? _tcp;
    StreamWriter? _writer;
    int _nextId;
    readonly ConcurrentDictionary<int, TaskCompletionSource<JsonNode?>> _pending = new();
    readonly SemaphoreSlim _sendLock = new(1, 1);

    public bool Connected { get; private set; }
    public event Action<JsonNode>? EventReceived;
    public event Action? ConnectionChanged;

    public async Task RunAsync(Func<Task> onFirstFailure)
    {
        bool triedStart = false;
        while (true)
        {
            if (!Connected)
            {
                try
                {
                    var tcp = new TcpClient();
                    await tcp.ConnectAsync("127.0.0.1", App.Settings.ControlPort).WaitAsync(TimeSpan.FromSeconds(2));
                    _tcp = tcp;
                    var s = tcp.GetStream();
                    _writer = new StreamWriter(s, new UTF8Encoding(false)) { AutoFlush = true, NewLine = "\n" };
                    Connected = true;
                    ConnectionChanged?.Invoke();
                    _ = Task.Run(() => ReadLoop(new StreamReader(s, Encoding.UTF8)));
                }
                catch
                {
                    if (!triedStart)
                    {
                        triedStart = true;
                        try { await onFirstFailure(); } catch { }
                    }
                }
            }
            await Task.Delay(1500);
        }
    }

    async Task ReadLoop(StreamReader r)
    {
        try
        {
            while (true)
            {
                var line = await r.ReadLineAsync();
                if (line == null) break;
                JsonNode? n;
                try { n = JsonNode.Parse(line); } catch { continue; }
                if (n == null) continue;
                if (n["id"] is JsonNode idn && _pending.TryRemove((int)idn, out var tcs))
                {
                    if ((bool?)n["ok"] == true) tcs.TrySetResult(n["result"]?.DeepClone());
                    else tcs.TrySetException(new EngineException((string?)n["error"] ?? "engine error"));
                }
                else if (n["event"] != null) EventReceived?.Invoke(n);
            }
        }
        catch { }
        Connected = false;
        foreach (var kv in _pending) kv.Value.TrySetException(new EngineException("engine disconnected"));
        _pending.Clear();
        try { _tcp?.Dispose(); } catch { }
        ConnectionChanged?.Invoke();
    }

    public async Task<JsonNode?> CallAsync(string cmd, object? args = null, int timeoutMs = 180000)
    {
        if (!Connected || _writer == null) throw new EngineException("the engine is not running");
        int id = Interlocked.Increment(ref _nextId);
        var tcs = new TaskCompletionSource<JsonNode?>(TaskCreationOptions.RunContinuationsAsynchronously);
        _pending[id] = tcs;
        var msg = new JsonObject { ["id"] = id, ["cmd"] = cmd, ["args"] = args == null ? new JsonObject() : JsonSerializer.SerializeToNode(args) };
        await _sendLock.WaitAsync();
        try { await _writer.WriteLineAsync(msg.ToJsonString()); }
        finally { _sendLock.Release(); }
        return await tcs.Task.WaitAsync(TimeSpan.FromMilliseconds(timeoutMs));
    }
}

public sealed class EngineException(string msg) : Exception(msg);

/// <summary>Starts the Python engine as a hidden child process (a Windows service in production).</summary>
public sealed class EngineProcess
{
    Process? _p;
    public bool OwnsProcess => _p is { HasExited: false };

    public Task StartAsync()
    {
        var s = App.Settings;
        if (!File.Exists(s.PythonPath) || !File.Exists(s.EnginePath))
        {
            App.UI?.TryEnqueue(() => App.AddLog($"cannot start the engine: check the Python and engine paths in Settings"));
            return Task.CompletedTask;
        }
        var psi = new ProcessStartInfo(s.PythonPath, $"-E -s -u \"{s.EnginePath}\" --port {s.ControlPort}")
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = false,  // the engine outlives this app: no pipes it could block on
            RedirectStandardError = false,
            WorkingDirectory = Path.GetDirectoryName(s.EnginePath)!,
        };
        psi.Environment["PYTHONIOENCODING"] = "utf-8";
        _p = Process.Start(psi);
        if (_p != null)
        {
            App.UI?.TryEnqueue(() => App.AddLog("engine process started"));
        }
        return Task.CompletedTask;
    }

    public async Task RestartAsync()
    {
        try { if (App.Engine.Connected) await App.Engine.CallAsync("shutdown", null, 3000); } catch { }
        try { if (_p is { HasExited: false }) _p.Kill(); } catch { }
        await Task.Delay(1200);
        await StartAsync();
    }
}

/// <summary>Reads the engine's shared-memory preview (depth, IR, people JSON) with the seqlock protocol.</summary>
public sealed class PreviewReader
{
    static string Name => $"KJT_Preview_v1_{App.Settings.ControlPort}";  // one per engine (see engine/shm.py)
    const int Hdr = 64;
    MemoryMappedFile? _mmf;
    MemoryMappedViewAccessor? _view;
    ulong _lastSeq;

    public sealed class Frame
    {
        public int W, H;
        public ulong Index;
        public bool HasIr;
        public ushort[] Depth = Array.Empty<ushort>();
        public ushort[] Ir = Array.Empty<ushort>();
        public JsonNode? Meta;
    }

    bool Open()
    {
        if (_view != null) return true;
        try
        {
            _mmf = MemoryMappedFile.OpenExisting(Name, MemoryMappedFileRights.Read);
            _view = _mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            return true;
        }
        catch { return false; }
    }

    public void Reset()
    {
        _view?.Dispose(); _mmf?.Dispose();
        _view = null; _mmf = null; _lastSeq = 0;
    }

    /// <summary>The newest complete frame, or null if nothing new.</summary>
    public Frame? TryRead(Frame? reuse = null, bool wantIr = true)
    {
        if (!Open()) return null;
        var v = _view!;
        try
        {
            if (v.ReadUInt32(0) != 0x504A544B) return null;
            for (int attempt = 0; attempt < 3; attempt++)
            {
                ulong s1 = v.ReadUInt64(8);
                if ((s1 & 1) == 1 || s1 == _lastSeq) { if (s1 == _lastSeq) return null; Thread.SpinWait(200); continue; }
                int w = (int)v.ReadUInt32(32), h = (int)v.ReadUInt32(36);
                uint flags = v.ReadUInt32(40), jl = v.ReadUInt32(44);
                var f = reuse ?? new Frame();
                if (f.Depth.Length != w * h) { f.Depth = new ushort[w * h]; f.Ir = new ushort[w * h]; }
                f.W = w; f.H = h; f.Index = v.ReadUInt64(16); f.HasIr = (flags & 2) != 0;
                v.ReadArray(Hdr, f.Depth, 0, w * h);
                if (f.HasIr && wantIr) v.ReadArray(Hdr + 2L * w * h, f.Ir, 0, w * h);
                var js = new byte[jl];
                v.ReadArray(Hdr + 4L * w * h, js, 0, (int)jl);
                ulong s2 = v.ReadUInt64(8);
                if (s1 != s2) continue;
                _lastSeq = s1;
                f.Meta = JsonNode.Parse(js);
                return f;
            }
        }
        catch { Reset(); }
        return null;
    }
}
