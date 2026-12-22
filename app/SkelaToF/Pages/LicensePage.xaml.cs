using System.Text.Json.Nodes;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Windows.ApplicationModel.DataTransfer;
using Windows.Storage.Pickers;

namespace SkelaToF.Pages;

public sealed partial class LicensePage : Page
{
    public LicensePage()
    {
        InitializeComponent();
        Loaded += async (_, _) => { App.StateChanged += Load; App.ConnectionChanged += Load; Load(); await App.RefreshStateAsync(); };
        Unloaded += (_, _) => { App.StateChanged -= Load; App.ConnectionChanged -= Load; };
    }

    void Load()
    {
        var s = App.State;
        if (!App.Engine.Connected || s == null)
        {
            StatusBar.Severity = InfoBarSeverity.Informational; StatusBar.Title = "Engine not running"; StatusBar.Message = "License details appear when the engine is connected.";
            return;
        }
        MachineId.Text = (string?)s["machine_id"] ?? "";
        var lic = s["license"];
        bool ok = (bool?)s["licensed"] == true;
        if (ok)
        {
            StatusBar.Severity = InfoBarSeverity.Success;
            StatusBar.Title = "Licensed";
            var exp = (string?)lic?["expires"];
            int? days = exp != null && DateTime.TryParse(exp, out var d) ? (int)(d - DateTime.Today).TotalDays : null;
            StatusBar.Message = exp == null ? "Perpetual license, tracking enabled." : $"Tracking enabled. {days} days remaining.";
            if (days is < 30) StatusBar.Severity = InfoBarSeverity.Warning;
        }
        else if ((string?)s["model_status"] == "building")
        {
            StatusBar.Severity = InfoBarSeverity.Informational;
            StatusBar.Title = "License OK: preparing the model for this GPU";
            StatusBar.Message = (string?)s["license_error"] ?? "";
        }
        else
        {
            StatusBar.Severity = InfoBarSeverity.Error;
            StatusBar.Title = lic is JsonObject ? "Licensed, but the model is not loaded" : "Not licensed: tracking is disabled";
            StatusBar.Message = (string?)s["license_error"] ?? "";
        }
        Customer.Text = (string?)lic?["customer"] ?? "–";
        Site.Text = string.IsNullOrEmpty((string?)lic?["site"]) ? "–" : (string)lic!["site"]!;
        LicId.Text = (string?)lic?["lic_id"] ?? "–";
        Issued.Text = (string?)lic?["issued"] ?? "–";
        Expires.Text = lic == null ? "–" : (string?)lic["expires"] ?? "Never";
        Players.Text = lic?["max_people"]?.ToString() ?? "–";
        Features.Text = lic?["features"] is JsonArray f ? string.Join(", ", f.Select(x => (string?)x)) : "–";
        var m = s["model"];
        Model.Text = m == null ? "Not loaded" : $"{(string?)m["model_id"]} (built {(string?)m["created"]}, loaded in {(double?)m["load_s"]} s)";
    }

    void Copy_Click(object sender, RoutedEventArgs e)
    {
        var dp = new DataPackage();
        dp.SetText(MachineId.Text);
        Clipboard.SetContent(dp);
    }

    async void Import_Click(object sender, RoutedEventArgs e)
    {
        var p = new FileOpenPicker();
        WinRT.Interop.InitializeWithWindow.Initialize(p, WinRT.Interop.WindowNative.GetWindowHandle(App.Main));
        p.FileTypeFilter.Add(".kjtlic");
        var file = await p.PickSingleFileAsync();
        if (file == null) return;
        try
        {
            var r = await App.CallAsync("import_license", new { path = file.Path }, refresh: true);
            var dlg = new ContentDialog
            {
                XamlRoot = XamlRoot, Title = (bool?)r?["licensed"] == true ? "License installed" : "License installed, model not loaded",
                Content = (bool?)r?["licensed"] == true ? $"Licensed to {(string?)r?["license"]?["customer"]}. Tracking is enabled." : (string?)r?["error"],
                CloseButtonText = "OK", DefaultButton = ContentDialogButton.Close,
            };
            await dlg.ShowAsync();
        }
        catch (Exception ex)
        {
            await new ContentDialog { XamlRoot = XamlRoot, Title = "License rejected", Content = ex.Message, CloseButtonText = "OK" }.ShowAsync();
        }
    }
}
