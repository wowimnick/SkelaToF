using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Controls.Primitives;

namespace SkelaToF.Pages;

public sealed partial class TrackingPage : Page
{
    bool _loading = true;
    CancellationTokenSource? _debounce;

    public TrackingPage()
    {
        InitializeComponent();
        for (int i = 1; i <= 8; i++) MaxPeople.Items.Add(new ComboBoxItem { Content = i == 1 ? "1 player" : $"{i} players", Tag = i.ToString() });
        Loaded += async (_, _) => { App.StateChanged += Load; Load(); await App.RefreshStateAsync(); };
        Unloaded += (_, _) => App.StateChanged -= Load;
    }

    static void Pick(ComboBox box, double value)
    {
        int best = 0;
        double bd = double.MaxValue;
        for (int i = 0; i < box.Items.Count; i++)
        {
            var d = Math.Abs(double.Parse((string)((ComboBoxItem)box.Items[i]).Tag) - value);
            if (d < bd) { bd = d; best = i; }
        }
        box.SelectedIndex = best;
    }

    static double Val(ComboBox box, double d) => box.SelectedItem is ComboBoxItem it ? double.Parse((string)it.Tag) : d;

    void Load()
    {
        var t = App.State?["config"]?["tracking"];
        if (t == null) return;
        _loading = true;
        var lim = (int?)App.State?["license"]?["max_people"] ?? 8;
        foreach (ComboBoxItem it in MaxPeople.Items) it.IsEnabled = int.Parse((string)it.Tag) <= lim;
        Pick(MaxPeople, (double?)t["max_people"] ?? 6);
        DetThr.Value = (double?)t["det_thr"] ?? 0.35;
        Temporal.IsOn = (bool?)t["temporal"] ?? true;
        Pick(Reid, (double?)t["reid_seconds"] ?? 30);
        Cross.Value = (double?)t["crossing_distance"] ?? 0.7;
        Pick(Confirm, (double?)t["confirm_frames"] ?? 5);
        MaxDesc.Text = $"How many people the game receives at once (your license allows up to {lim})";
        UpdateTexts();
        _loading = false;
    }

    void UpdateTexts()
    {
        if (DetText == null || CrossText == null) return;
        DetText.Text = $"{DetThr.Value:0.00}";
        CrossText.Text = $"{Cross.Value:0.00} m";
    }

    void Combo_Changed(object sender, SelectionChangedEventArgs e) => Save();
    void Slider_Changed(object sender, RangeBaseValueChangedEventArgs e) { UpdateTexts(); Save(); }
    void Toggle_Changed(object sender, RoutedEventArgs e) => Save();

    async void Save()
    {
        if (_loading) return;
        _debounce?.Cancel();
        var cts = _debounce = new CancellationTokenSource();
        try { await Task.Delay(300, cts.Token); } catch { return; }
        try
        {
            await App.CallAsync("set_config", new
            {
                tracking = new
                {
                    max_people = (int)Val(MaxPeople, 6), det_thr = Math.Round(DetThr.Value, 2), temporal = Temporal.IsOn,
                    reid_seconds = Val(Reid, 30), crossing_distance = Math.Round(Cross.Value, 2), confirm_frames = (int)Val(Confirm, 5),
                },
            });
        }
        catch { }
    }
}
