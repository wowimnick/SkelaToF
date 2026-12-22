using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace SkelaToF.Pages;

public sealed partial class SettingsPage : Page
{
    bool _loading = true;

    public SettingsPage()
    {
        InitializeComponent();
        var s = App.Settings;
        ThemeBox.SelectedIndex = s.Theme switch { "Light" => 0, "Dark" => 1, _ => 2 };
        AutoStart.IsOn = s.AutoStartEngine;
        CloseToTray.IsOn = s.CloseToTray;
        try { StartWin.IsOn = Services.StartWithWindows.Enabled; } catch { }
        PyPath.Text = s.PythonPath;
        EnginePath.Text = s.EnginePath;
        var v = typeof(App).Assembly.GetName().Version;
        AboutText.Text = $"Version {v?.ToString(3)} · Windows App SDK · engine control port {s.ControlPort}";
        _loading = false;
    }

    void Theme_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (_loading || ThemeBox.SelectedItem is not ComboBoxItem it) return;
        App.Settings.Theme = (string)it.Tag;
        App.Settings.Save();
        App.ApplyTheme(MainWindow.ThemeFromSetting(App.Settings.Theme));
    }

    void AutoStart_Toggled(object sender, RoutedEventArgs e)
    {
        if (_loading) return;
        App.Settings.AutoStartEngine = AutoStart.IsOn;
        App.Settings.Save();
    }

    void CloseToTray_Toggled(object sender, RoutedEventArgs e)
    {
        if (_loading) return;
        App.Settings.CloseToTray = CloseToTray.IsOn;
        App.Settings.Save();
    }

    void StartWin_Toggled(object sender, RoutedEventArgs e)
    {
        if (_loading) return;
        try { Services.StartWithWindows.Enabled = StartWin.IsOn; }
        catch (Exception ex) { App.Notify(InfoBarSeverity.Error, "Could not change Start with Windows", ex.Message); }
    }

    void Save_Click(object sender, RoutedEventArgs e)
    {
        App.Settings.PythonPath = PyPath.Text.Trim();
        App.Settings.EnginePath = EnginePath.Text.Trim();
        App.Settings.Save();
    }

    async void Restart_Click(object sender, RoutedEventArgs e) => await App.EngineProc.RestartAsync();
}
