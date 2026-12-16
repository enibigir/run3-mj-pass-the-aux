#!/usr/bin/env python3
"""Overlay the histograms that sample_validation_plots.py wrote for several tags.

  sample_validation_plots.py m1000.root --tag M1000
  sample_validation_plots.py m2000.root --tag M2000
  compare_samples.py M1000 M2000

A tag is read from <base>_<tag>_hists.root. Use LABEL=file.root for a file with
any other name. Needs only PyROOT.
"""

import argparse
import math
import os

import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gErrorIgnoreLevel = ROOT.kWarning
ROOT.gStyle.SetOptStat(0)

# Colorblind-checked in this order; line styles also separate tags in greyscale.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
LINE_STYLES = (1, 7, 2, 9, 5, 10, 4, 3)

LOGY = {"h_pt", "h_energy", "h_ht"}


def get_args():
    p = argparse.ArgumentParser(
        description="Overlay validation histograms from several tags")
    p.add_argument("tags", nargs="+", metavar="TAG",
                   help="Tag such as M1000, or LABEL=file.root "
                        "(at most %d)" % len(COLORS))
    p.add_argument("--base", default="sample_validation_plots",
                   help="--out of the original runs, without its extension; may "
                        "include a directory (default: %(default)s)")
    p.add_argument("--out", default=None,
                   help="Output file (default: compare_<tags>.pdf). A PDF has "
                        "one page per histogram; other formats give one file "
                        "per histogram.")
    p.add_argument("--norm", choices=["area", "none"], default="area",
                   help="'area' scales each histogram to 1, overflow included, "
                        "to compare shapes; 'none' keeps raw counts "
                        "(default: %(default)s)")
    p.add_argument("--hists", nargs="+", metavar="NAME",
                   help="Only these histograms, e.g. --hists gluino_mass ht")
    p.add_argument("--logy", action="store_true",
                   help="Log y axis everywhere (default: pt, energy, ht only)")
    args = p.parse_args()

    args.inputs = []
    for item in args.tags:
        label, sep, path = item.partition("=")
        if not label or (sep and not path):
            p.error("bad input %r: use TAG or LABEL=file.root" % item)
        args.inputs.append(
            (label, path or "%s_%s_hists.root" % (args.base, label)))
    labels = [label for label, _ in args.inputs]
    if len(set(labels)) < len(labels):
        p.error("each tag must be different")
    if len(labels) > len(COLORS):
        p.error("at most %d tags can be told apart on one plot" % len(COLORS))

    if args.out is None:
        args.out = "compare_%s.pdf" % "_".join(
            label.replace("/", "-").replace(" ", "-") for label in labels)
    ext = os.path.splitext(args.out)[1].lower()
    if ext not in (".pdf", ".png", ".svg", ".eps", ".jpg"):
        p.error("--out must end in .pdf, .png, .svg, .eps or .jpg")
    return args


def read_hists(path):
    """{name: histogram} in file order, detached from the file."""
    if not os.path.exists(path) and "://" not in path:
        raise SystemExit("file not found: %s" % path)
    f = ROOT.TFile.Open(path)
    if not f or f.IsZombie():
        raise SystemExit("could not open %s" % path)
    hists = {}
    for key in f.GetListOfKeys():
        obj = key.ReadObj()
        if isinstance(obj, ROOT.TH1):       # TH2 derives from TH1
            obj.SetDirectory(0)
            hists[key.GetName()] = obj
    f.Close()
    if not hists:
        raise SystemExit("no histograms in %s" % path)
    return hists


def total(h):
    """Sum of all bins, underflow and overflow included."""
    return sum(h.GetBinContent(i) for i in range(h.GetNcells()))


def check_binning(name, entries):
    def binning(h):
        return [(a.GetNbins(), a.GetXmin(), a.GetXmax())
                for a in (h.GetXaxis(), h.GetYaxis())]
    label0, first, _ = entries[0]
    for label, h, _ in entries[1:]:
        if binning(h) != binning(first):
            raise SystemExit("%s is binned differently in %s and %s"
                             % (name, label0, label))


def y_title(name, h, norm):
    title = h.GetYaxis().GetTitle()
    if norm == "none":
        return title
    if name == "h_flagbits":                # several entries per gluino
        return "Fraction of set flags"
    return "Fraction of %s" % title.lower()


def draw_overlay(name, entries, args):
    """entries: [(label, histogram, style index)]"""
    c = ROOT.TCanvas("c_" + name, name, 900, 600)
    c.SetLeftMargin(0.12)
    c.SetRightMargin(0.25)                  # the legend sits outside the frame
    c.SetTicks(1, 1)
    logy = args.logy or name in LOGY
    c.SetLogy(logy)
    if name == "h_flagbits":
        c.SetBottomMargin(0.38)

    filled = [b for _, h, _ in entries for b in
              (h.GetBinContent(i) for i in range(1, h.GetNbinsX() + 1)) if b > 0]
    top = max(filled) if filled else 1.0
    first = entries[0][1]
    first.GetYaxis().SetTitle(y_title(name, first, args.norm))
    first.GetYaxis().SetTitleOffset(1.5)
    first.SetMinimum(0.5 * min(filled) if logy and filled else 0.0)
    first.SetMaximum(top * (2.0 if logy else 1.1))
    if name == "h_flagbits":
        first.LabelsOption("v")
        first.GetXaxis().SetTitle("")

    height = 0.11 * len(entries)
    legend = ROOT.TLegend(0.765, max(0.1, 0.90 - height), 0.995, 0.90)
    legend.SetBorderSize(0)
    legend.SetFillStyle(0)
    legend.SetTextFont(42)
    legend.SetTextSize(0.030)
    legend.SetMargin(0.22)
    for i, (label, h, style) in enumerate(entries):
        h.SetLineColor(ROOT.TColor.GetColor(COLORS[style]))
        h.SetLineStyle(LINE_STYLES[style])
        h.SetLineWidth(2)
        h.Draw("HIST" if i == 0 else "HIST SAME")
        detail = "%d entries" % h.GetEntries()
        if name not in ("h_flagbits", "h_dau_pdgid") and h.GetEntries():
            detail += ", #mu = %.4g" % h.GetMean()
        legend.AddEntry(h, "#splitline{%s}{#scale[0.8]{%s}}" % (label, detail), "l")
    legend.Draw()
    c.Update()
    return c, legend


def draw_side_by_side(name, entries, args):
    """2D histograms cannot be overlaid: one pad per tag, common color scale."""
    ncols = int(math.ceil(math.sqrt(len(entries))))
    nrows = int(math.ceil(len(entries) / float(ncols)))
    c = ROOT.TCanvas("c_" + name, name, 600 * ncols, 500 * nrows)
    c.Divide(ncols, nrows)
    top = max(h.GetMaximum() for _, h, _ in entries)
    for i, (label, h, _) in enumerate(entries, start=1):
        pad = c.cd(i)
        pad.SetRightMargin(0.15)
        h.SetTitle("%s: %s" % (label, h.GetTitle()))
        if top > 0:
            h.SetMaximum(top)
        h.Draw("COLZ")
    c.Update()
    return c, None


def main():
    args = get_args()
    inputs = []
    for label, path in args.inputs:
        print("%-12s %s" % (label, path))
        inputs.append((label, read_hists(path)))

    names = list(dict.fromkeys(n for _, hists in inputs for n in hists))
    if args.hists:
        wanted = ["h_" + n if "h_" + n in names else n for n in args.hists]
        unknown = [n for n in wanted if n not in names]
        if unknown:
            raise SystemExit("unknown histogram(s): %s\navailable: %s" % (
                ", ".join(unknown),
                ", ".join(n[2:] if n.startswith("h_") else n for n in names)))
        names = list(dict.fromkeys(wanted))

    pages = []                              # keeps ROOT objects alive
    skipped = []
    for name in names:
        # style index follows the tag, so a tag looks the same on every page
        entries = [(label, hists[name], i)
                   for i, (label, hists) in enumerate(inputs) if name in hists]
        absent = [label for label, hists in inputs if name not in hists]
        if absent:
            print("[warn] %s is missing for: %s" % (name, ", ".join(absent)))
        check_binning(name, entries)
        totals = [total(h) for _, h, _ in entries]
        if not any(totals):
            skipped.append(name)
            continue
        if args.norm == "area":
            for (_, h, _), n in zip(entries, totals):
                if n:
                    h.Scale(1.0 / n)
        is_2d = isinstance(entries[0][1], ROOT.TH2)
        draw = draw_side_by_side if is_2d else draw_overlay
        pages.append((name,) + draw(name, entries, args))

    if skipped:
        print("[info] skipped, empty for every tag: %s" % ", ".join(skipped))
    if not pages:
        raise SystemExit("nothing to plot")

    stem, ext = os.path.splitext(args.out)
    if ext.lower() == ".pdf":
        pages[0][1].Print(args.out + "[")   # opens the file, prints no page
        for page in pages:
            page[1].Print(args.out)
        pages[-1][1].Print(args.out + "]")
        print("Saved %d page(s) to %s" % (len(pages), args.out))
    else:
        for page in pages:
            name = page[0][2:] if page[0].startswith("h_") else page[0]
            page[1].SaveAs("%s_%s%s" % (stem, name, ext))
        print("Saved %d plot(s) as %s_<name>%s" % (len(pages), stem, ext))


if __name__ == "__main__":
    main()
