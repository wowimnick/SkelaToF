using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;

namespace SkelaToF.Services;

/// <summary>App-wide tweaks to stock controls.</summary>
public static class UiFix
{
    /// <summary>Number fields: remove the text box's clear (x) button, which covers the value in narrow fields.</summary>
    public static void Apply(DependencyObject root)
    {
        int n = VisualTreeHelper.GetChildrenCount(root);
        for (int i = 0; i < n; i++)
        {
            var c = VisualTreeHelper.GetChild(root, i);
            if (c is Button b && b.Name == "DeleteButton" && HasNumberBoxParent(b))
            {
                b.Width = 0; b.MinWidth = 0; b.Margin = new Thickness(0); b.Padding = new Thickness(0);
                b.Opacity = 0; b.IsHitTestVisible = false; b.IsTabStop = false;
                continue;
            }
            Apply(c);
        }
    }

    static bool HasNumberBoxParent(DependencyObject d)
    {
        for (var p = VisualTreeHelper.GetParent(d); p != null; p = VisualTreeHelper.GetParent(p))
            if (p is NumberBox) return true;
        return false;
    }
}
