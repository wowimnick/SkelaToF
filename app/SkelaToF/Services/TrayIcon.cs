using System.Runtime.InteropServices;

namespace SkelaToF.Services;

/// <summary>Notification-area (tray) icon through the Win32 shell API (WinUI 3 has none built in). Must be created on
/// the UI thread: its hidden window receives the icon's mouse messages through that thread's message loop.</summary>
public sealed class TrayIcon : IDisposable
{
    public sealed record Item(string Text, Action OnClick, bool Checked = false, bool Enabled = true, bool Bold = false);

    public event Action? Activated;          // left click / double click
    public Func<List<Item?>>? MenuItems;     // built when the menu opens (null entries are separators)

    const int WM_APP_TRAY = 0x8001, WM_LBUTTONUP = 0x0202, WM_RBUTTONUP = 0x0205, WM_CONTEXTMENU = 0x007B;
    const int NIM_ADD = 0, NIM_MODIFY = 1, NIM_DELETE = 2, NIM_SETVERSION = 4;
    const int NIF_MESSAGE = 1, NIF_ICON = 2, NIF_TIP = 4, NIF_INFO = 0x10, NIF_SHOWTIP = 0x80;
    const int NIIF_INFO = 1, NIIF_WARNING = 2, NOTIFYICON_VERSION_4 = 4;
    const uint MF_STRING = 0, MF_SEPARATOR = 0x800, MF_CHECKED = 8, MF_GRAYED = 1, TPM_RETURNCMD = 0x100, TPM_RIGHTBUTTON = 2;

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct NOTIFYICONDATA
    {
        public int cbSize; public IntPtr hWnd; public int uID; public int uFlags; public int uCallbackMessage; public IntPtr hIcon;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string szTip;
        public int dwState; public int dwStateMask;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 256)] public string szInfo;
        public int uVersion;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 64)] public string szInfoTitle;
        public int dwInfoFlags; public Guid guidItem; public IntPtr hBalloonIcon;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct WNDCLASSEX
    {
        public int cbSize; public int style; public WndProc lpfnWndProc; public int cbClsExtra; public int cbWndExtra;
        public IntPtr hInstance; public IntPtr hIcon; public IntPtr hCursor; public IntPtr hbrBackground;
        public string? lpszMenuName; public string lpszClassName; public IntPtr hIconSm;
    }

    [StructLayout(LayoutKind.Sequential)] struct POINT { public int X, Y; }
    delegate IntPtr WndProc(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);

    [DllImport("shell32.dll", CharSet = CharSet.Unicode)] static extern bool Shell_NotifyIcon(int msg, ref NOTIFYICONDATA d);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern ushort RegisterClassEx(ref WNDCLASSEX c);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    static extern IntPtr CreateWindowEx(int ex, string cls, string name, int style, int x, int y, int w, int h, IntPtr parent, IntPtr menu, IntPtr inst, IntPtr p);
    [DllImport("user32.dll")] static extern bool DestroyWindow(IntPtr h);
    [DllImport("user32.dll")] static extern IntPtr DefWindowProc(IntPtr h, uint m, IntPtr w, IntPtr l);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern uint RegisterWindowMessage(string s);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    static extern IntPtr LoadImage(IntPtr inst, string name, uint type, int cx, int cy, uint flags);
    [DllImport("user32.dll")] static extern bool DestroyIcon(IntPtr h);
    [DllImport("user32.dll")] static extern IntPtr CreatePopupMenu();
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern bool AppendMenu(IntPtr m, uint flags, UIntPtr id, string? text);
    [DllImport("user32.dll")] static extern bool SetMenuDefaultItem(IntPtr m, uint item, uint byPos);
    [DllImport("user32.dll")] static extern int TrackPopupMenuEx(IntPtr m, uint flags, int x, int y, IntPtr h, IntPtr p);
    [DllImport("user32.dll")] static extern bool DestroyMenu(IntPtr m);
    [DllImport("user32.dll")] static extern bool GetCursorPos(out POINT p);
    [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr GetModuleHandle(string? name);

    readonly WndProc _proc;  // kept alive: the window calls it
    readonly IntPtr _hwnd, _icon;
    readonly uint _taskbarCreated;
    string _tip;
    bool _added;

    public TrayIcon(string iconPath, string tip)
    {
        _tip = tip;
        _proc = Proc;
        var cls = "KJTTrayWindow";
        var wc = new WNDCLASSEX { cbSize = Marshal.SizeOf<WNDCLASSEX>(), lpfnWndProc = _proc, hInstance = GetModuleHandle(null), lpszClassName = cls };
        RegisterClassEx(ref wc);
        _hwnd = CreateWindowEx(0, cls, "SkelaToF tray", 0, 0, 0, 0, 0, IntPtr.Zero, IntPtr.Zero, wc.hInstance, IntPtr.Zero);
        _icon = LoadImage(IntPtr.Zero, iconPath, 1 /* IMAGE_ICON */, 16, 16, 0x10 /* LR_LOADFROMFILE */);
        _taskbarCreated = RegisterWindowMessage("TaskbarCreated");
        Add();
    }

    NOTIFYICONDATA Data(int flags) => new()
    {
        cbSize = Marshal.SizeOf<NOTIFYICONDATA>(), hWnd = _hwnd, uID = 1, uFlags = flags,
        uCallbackMessage = WM_APP_TRAY, hIcon = _icon, szTip = _tip, szInfo = "", szInfoTitle = "",
    };

    void Add()
    {
        var d = Data(NIF_MESSAGE | NIF_ICON | NIF_TIP | NIF_SHOWTIP);
        _added = Shell_NotifyIcon(NIM_ADD, ref d);
        d.uVersion = NOTIFYICON_VERSION_4;
        Shell_NotifyIcon(NIM_SETVERSION, ref d);
    }

    /// <summary>Hover text (up to 127 characters).</summary>
    public void SetTip(string tip)
    {
        tip = tip.Length > 127 ? tip[..127] : tip;
        if (tip == _tip) return;
        _tip = tip;
        var d = Data(NIF_TIP | NIF_SHOWTIP);
        Shell_NotifyIcon(NIM_MODIFY, ref d);
    }

    /// <summary>Windows notification from the tray icon.</summary>
    public void ShowBalloon(string title, string text, bool warning = false)
    {
        var d = Data(NIF_INFO);
        d.szInfoTitle = title.Length > 63 ? title[..63] : title;
        d.szInfo = text.Length > 255 ? text[..255] : text;
        d.dwInfoFlags = warning ? NIIF_WARNING : NIIF_INFO;
        Shell_NotifyIcon(NIM_MODIFY, ref d);
    }

    IntPtr Proc(IntPtr h, uint msg, IntPtr w, IntPtr l)
    {
        if (msg == WM_APP_TRAY)
        {
            int ev = (int)((long)l & 0xFFFF);  // NOTIFYICON_VERSION_4: event in LOWORD(lParam)
            if (ev == WM_LBUTTONUP) Activated?.Invoke();
            else if (ev == WM_RBUTTONUP || ev == WM_CONTEXTMENU) ShowMenu();
            return IntPtr.Zero;
        }
        if (msg == _taskbarCreated && _taskbarCreated != 0) { Add(); return IntPtr.Zero; }  // Explorer restarted
        return DefWindowProc(h, msg, w, l);
    }

    void ShowMenu()
    {
        var items = MenuItems?.Invoke() ?? new();
        var m = CreatePopupMenu();
        for (int i = 0; i < items.Count; i++)
        {
            var it = items[i];
            if (it == null) { AppendMenu(m, MF_SEPARATOR, UIntPtr.Zero, null); continue; }
            AppendMenu(m, MF_STRING | (it.Checked ? MF_CHECKED : 0) | (it.Enabled ? 0 : MF_GRAYED), (UIntPtr)(i + 1), it.Text);
            if (it.Bold) SetMenuDefaultItem(m, (uint)(i + 1), 0);
        }
        GetCursorPos(out var p);
        SetForegroundWindow(_hwnd);  // so the menu closes when clicking elsewhere
        int cmd = TrackPopupMenuEx(m, TPM_RETURNCMD | TPM_RIGHTBUTTON, p.X, p.Y, _hwnd, IntPtr.Zero);
        DestroyMenu(m);
        if (cmd > 0 && items[cmd - 1] is { Enabled: true } sel) sel.OnClick();
    }

    public void Dispose()
    {
        if (_added)
        {
            var d = Data(0);
            Shell_NotifyIcon(NIM_DELETE, ref d);
            _added = false;
        }
        if (_icon != IntPtr.Zero) DestroyIcon(_icon);
        DestroyWindow(_hwnd);
    }
}

/// <summary>"Start with Windows": a value under HKCU\...\Run that starts the app hidden in the tray at sign-in.</summary>
public static class StartWithWindows
{
    const string Key = @"Software\Microsoft\Windows\CurrentVersion\Run", Name = "SkelaToF",
        OldName = "KJT Body Tracker";  // the app's name before it became SkelaToF

    /// <summary>Carries the setting over from an install made under the app's old name.</summary>
    public static void Migrate()
    {
        using var k = Microsoft.Win32.Registry.CurrentUser.OpenSubKey(Key, true);
        if (k?.GetValue(OldName) is not string old) return;
        // only an entry of this same installation (another copy may still be installed under the old name)
        if (!old.Contains(Path.TrimEndingDirectorySeparator(AppContext.BaseDirectory), StringComparison.OrdinalIgnoreCase)) return;
        Enabled = true;
        k.DeleteValue(OldName, false);
    }

    public static bool Enabled
    {
        get
        {
            using var k = Microsoft.Win32.Registry.CurrentUser.OpenSubKey(Key);
            return k?.GetValue(Name) is string;
        }
        set
        {
            using var k = Microsoft.Win32.Registry.CurrentUser.CreateSubKey(Key);
            if (value) k.SetValue(Name, $"\"{Environment.ProcessPath}\" --tray");
            else k.DeleteValue(Name, false);
        }
    }
}
