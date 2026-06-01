import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter, label
from scipy.ndimage import center_of_mass
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


# ------------------------------------------------------------
# Read file
# ------------------------------------------------------------

def read_matrix(filename):
    data = np.loadtxt(filename)

    energy = data[:, 0]
    logt = data[:, 1]
    counts = data[:, 2]

    return energy, logt, counts


# ------------------------------------------------------------
# Convert list into 2D matrix
# ------------------------------------------------------------

def build_matrix(energy, logt, counts):

    unique_energy = np.unique(energy)
    unique_logt = np.unique(logt)

    nx = len(unique_energy)
    ny = len(unique_logt)

    # Transpose so matrix[y, x]
    matrix = counts.reshape(nx, ny).T

    return unique_energy, unique_logt, matrix


# ------------------------------------------------------------
# Find intense regions via watershed segmentation
# ------------------------------------------------------------

def find_regions(matrix,
                 energies,
                 logtimes,
                 sigma=0.3,
                 threshold_fraction=0.1,
                 min_peak_distance_keV=5.0,
                 max_width_keV=100.0,
                 max_height_logt=3.0):
    """
    Detect decay regions using watershed segmentation.

    1. Smooth lightly to suppress noise.
    2. Threshold to a binary mask of candidate signal pixels.
    3. Find local maxima as watershed seeds — each maximum becomes its own
       region, so nearby peaks at the same energy are never merged.
    4. Watershed floods outward from each seed, stopping at the valley
       between neighbouring peaks.
    5. Size cuts reject any region wider than max_width_keV or taller than
       max_height_logt (catches noise blobs and genuine merges that slipped
       through).

    Parameters
    ----------
    sigma : float
        Gaussian smoothing width in pixels before detection.
    threshold_fraction : float
        Pixels below this fraction of the global peak are masked out before
        watershed, keeping seeds inside real signal.
    min_peak_distance_keV : float
        Minimum physical separation between two seed peaks in energy.
        Prevents the same blob spawning multiple seeds.
    max_width_keV : float
        Maximum allowed region width in keV.  Wider regions are discarded.
    max_height_logt : float
        Maximum allowed region height in log10(t) units.  Taller regions
        are discarded.
    """

    keV_per_px  = float(np.diff(energies).mean())
    logt_per_px = float(np.diff(logtimes).mean())

    min_peak_distance_px = max(1, int(round(min_peak_distance_keV / keV_per_px)))

    smooth = gaussian_filter(matrix, sigma=sigma)

    # Binary mask: only consider pixels above the threshold
    threshold = threshold_fraction * smooth.max()
    mask = smooth > threshold

    # Find local maxima within the mask as watershed seeds
    coords = peak_local_max(
        smooth,
        min_distance=min_peak_distance_px,
        labels=mask,
    )

    seed_image = np.zeros(smooth.shape, dtype=np.int32)
    for i, (r, c) in enumerate(coords, start=1):
        seed_image[r, c] = i

    # Watershed on the inverted smoothed image (flood from peaks into valleys)
    labels = watershed(-smooth, markers=seed_image, mask=mask)

    regions = []
    nlabels = seed_image.max()

    for i in range(1, nlabels + 1):

        region_mask = labels == i
        if not region_mask.any():
            continue

        # Bounding box in pixels
        rows = np.where(region_mask.any(axis=1))[0]
        cols = np.where(region_mask.any(axis=0))[0]

        height_px = rows[-1] - rows[0] + 1
        width_px  = cols[-1] - cols[0] + 1

        height_logt = height_px * logt_per_px
        width_keV   = width_px  * keV_per_px

        # Size cuts
        if width_keV > max_width_keV:
            continue
        if height_logt > max_height_logt:
            continue

        intensity = float(smooth[region_mask].sum())
        cy, cx = center_of_mass(smooth, labels, i)

        regions.append({
            "x":          cx,
            "y":          cy,
            "intensity":  intensity,
            "pixels":     int(region_mask.sum()),
            "width_keV":  width_keV,
            "height_logt": height_logt,
            # bounding box in physical units (for plotting)
            "bbox_x0": energies[cols[0]],
            "bbox_x1": energies[cols[-1]],
            "bbox_y0": logtimes[rows[0]],
            "bbox_y1": logtimes[rows[-1]],
        })

    return smooth, regions


# ------------------------------------------------------------
# Convert centroid into physical values
# ------------------------------------------------------------

def analyse_regions(regions, energies, logtimes):

    results = []

    for r in regions:

        x = int(round(r["x"]))
        y = int(round(r["y"]))

        energy = energies[x]

        logt = logtimes[y]

        half_life = 10 ** logt

        results.append({
            "energy_keV":        energy,
            "log10_half_life":   logt,
            "half_life":         half_life,
            "half_life_sec":     half_life * 1e-9,
            "intensity":         r["intensity"],
            "pixels":            r["pixels"],
            "width_keV":         r["width_keV"],
            "height_logt":       r["height_logt"],
            "bbox_x0":           r["bbox_x0"],
            "bbox_x1":           r["bbox_x1"],
            "bbox_y0":           r["bbox_y0"],
            "bbox_y1":           r["bbox_y1"],
        })

    return results


# ------------------------------------------------------------
# Load NDS alpha database
# ------------------------------------------------------------

def load_alpha_database(csv_path):
    df = pd.read_csv(csv_path)

    # Keep only rows with a valid half-life in seconds and an energy
    df = df.dropna(subset=["half_life_sec", "energy"])

    # Ensure numeric
    df["half_life_sec"] = pd.to_numeric(df["half_life_sec"], errors="coerce")
    df["energy"] = pd.to_numeric(df["energy"], errors="coerce")
    df = df.dropna(subset=["half_life_sec", "energy"])

    return df


# ------------------------------------------------------------
# Match measured results to database entries
# ------------------------------------------------------------

def identify_nuclei(results,
                    alpha_db,
                    energy_offset_keV=-50.0,
                    energy_window_keV=100.0,
                    hl_factor=10.0):
    """
    For each detected region, search the alpha database for matching nuclei.

    Parameters
    ----------
    results : list of dicts from analyse_regions
        'energy_keV'   – measured alpha energy (keV), matrix units
        'half_life_sec'– measured half-life in seconds
    alpha_db : pd.DataFrame
        NDS alpha database with columns 'energy', 'half_life_sec', etc.
    energy_offset_keV : float
        Additive correction applied to the *measured* energy before
        comparison.  Compensates for a known systematic shift in the
        matrix axes.  Default -50 keV.
    energy_window_keV : float
        ±window (keV) around the corrected measured energy used to
        accept a database entry as a candidate.  Default 100 keV.
    hl_factor : float
        Multiplicative tolerance on the half-life.  A database entry is
        accepted when its half-life lies within
        [measured / hl_factor, measured * hl_factor].
        Default 10 (one order of magnitude either way).

    Returns
    -------
    list of dicts – one per region, with 'matches' key added.
    """

    identified = []

    for r in results:

        corrected_energy = r["energy_keV"] + energy_offset_keV
        measured_hl_sec  = r["half_life_sec"]

        # Energy window
        e_lo = corrected_energy - energy_window_keV
        e_hi = corrected_energy + energy_window_keV

        # Half-life window (multiplicative)
        hl_lo = measured_hl_sec / hl_factor
        hl_hi = measured_hl_sec * hl_factor

        mask = (
            (alpha_db["energy"]       >= e_lo) &
            (alpha_db["energy"]       <= e_hi) &
            (alpha_db["half_life_sec"] >= hl_lo) &
            (alpha_db["half_life_sec"] <= hl_hi)
        )

        candidates = alpha_db[mask].copy()

        # Score by combined distance (normalised)
        if len(candidates) > 0:
            de  = np.abs(candidates["energy"]        - corrected_energy) / energy_window_keV
            dhl = np.abs(np.log10(candidates["half_life_sec"])
                         - np.log10(measured_hl_sec))           / np.log10(hl_factor)
            candidates["score"] = de + dhl
            candidates = candidates.sort_values("score")

        matches = []
        for _, row in candidates.iterrows():
            matches.append({
                "nuclide":      f"{row['name']}-{int(row['a'])}",
                "z":            int(row["z"]),
                "n":            int(row["n"]),
                "a":            int(row["a"]),
                "db_energy_keV":  row["energy"],
                "db_half_life_sec": row["half_life_sec"],
                "score":        row["score"],
            })

        entry = dict(r)
        entry["corrected_energy_keV"] = corrected_energy
        entry["matches"] = matches
        identified.append(entry)

    return identified


# ------------------------------------------------------------
# Print results
# ------------------------------------------------------------

def print_results(identified):

    print("\nDetected decay regions:\n")

    for i, r in enumerate(identified):

        print(f"Region {i + 1}")
        print(f"  Measured energy (raw)      : {r['energy_keV']:.1f} keV")
        print(f"  Measured energy (corrected): {r['corrected_energy_keV']:.1f} keV")
        print(f"  log10(T1/2)                : {r['log10_half_life']:.3f}")
        print(f"  Half-life                  : {r['half_life']:.3e} ns  "
              f"({r['half_life_sec']:.3e} s)")
        print(f"  Intensity                  : {r['intensity']:.3e}")

        if r["matches"]:
            print(f"  Candidate nuclei ({len(r['matches'])} found, sorted by score):")
            for m in r["matches"]:
                print(f"    {m['nuclide']:12s}  "
                      f"E={m['db_energy_keV']:.1f} keV  "
                      f"T1/2={m['db_half_life_sec']:.3e} s  "
                      f"score={m['score']:.3f}")
        else:
            print("  Candidate nuclei: none found")

        print()


# ------------------------------------------------------------
# Plot
# ------------------------------------------------------------

def plot_results(energies,
                 logtimes,
                 smooth,
                 identified):

    fig, ax = plt.subplots(figsize=(8, 6))

    extent = [
        energies.min(),
        energies.max(),
        logtimes.min(),
        logtimes.max()
    ]

    im = ax.imshow(
        smooth,
        origin="lower",
        aspect="auto",
        extent=extent,
    )

    ax.set_title("Detected Regions")
    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel("log10(Time / ns)")

    for r in identified:

        cx = r["energy_keV"]
        cy = r["log10_half_life"]

        # Draw the actual bounding box of the watershed region
        x0, x1 = r["bbox_x0"], r["bbox_x1"]
        y0, y1 = r["bbox_y0"], r["bbox_y1"]
        rect = plt.matplotlib.patches.Rectangle(
            (x0, y0),
            width=x1 - x0,
            height=y1 - y0,
            edgecolor="red",
            facecolor="none",
            linewidth=1.5,
        )
        ax.add_patch(rect)
        ax.plot(cx, cy, "r+", markersize=6)

        if r["matches"]:
            nuclide_str = r["matches"][0]["nuclide"]
        else:
            nuclide_str = "unknown"

        label_text = (
            f"E={r['corrected_energy_keV']:.1f} keV\n"
            f"T1/2={r['half_life']:.2e} ns\n"
            f"{nuclide_str}"
        )

        ax.text(
            x1,
            cy,
            label_text,
            color="white",
            fontsize=8,
            va="center",
            bbox=dict(facecolor="black", alpha=0.7),
        )

    plt.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Find decay regions in E vs log(T) matrices and identify nuclei"
    )

    parser.add_argument("filename",
                        help="Input .d2t file")
    parser.add_argument("--alpha-db",
                        default="nds_alpha_data_export.csv",
                        help="Path to NDS alpha database CSV "
                             "(default: nds_alpha_data_export.csv)")
    parser.add_argument("--sigma",
                        type=float, default=0.3,
                        help="Gaussian smoothing width in pixels (default: 2.0)")
    parser.add_argument("--threshold",
                        type=float, default=0.1,
                        help="Threshold fraction of peak for signal mask "
                             "(default: 0.15)")
    parser.add_argument("--min-peak-distance",
                        type=float, default=10.0,
                        help="Minimum separation between seed peaks in keV "
                             "(default: 50)")
    parser.add_argument("--max-width",
                        type=float, default=100.0,
                        help="Maximum region width in keV; wider regions are "
                             "discarded (default: 100)")
    parser.add_argument("--max-height",
                        type=float, default=3.0,
                        help="Maximum region height in log10(t) units; taller "
                             "regions are discarded (default: 3.0)")
    parser.add_argument("--energy-offset",
                        type=float, default=-50.0,
                        help="Additive energy offset applied to measured "
                             "energies before database lookup, in keV "
                             "(default: -50)")
    parser.add_argument("--energy-window",
                        type=float, default=50.0,
                        help="±energy search window around corrected "
                             "measured energy, in keV (default: 100)")
    parser.add_argument("--hl-factor",
                        type=float, default=1.5,
                        help="Multiplicative half-life tolerance: accept "
                             "database entries within [T/f, T*f] of the "
                             "measured value (default: 10)")

    args = parser.parse_args()

    # Read matrix file
    energy, logt, counts = read_matrix(args.filename)

    # Build 2-D matrix
    energies, logtimes, matrix = build_matrix(energy, logt, counts)

    # Find intense regions via watershed
    smooth, regions = find_regions(
        matrix,
        energies,
        logtimes,
        sigma=args.sigma,
        threshold_fraction=args.threshold,
        min_peak_distance_keV=args.min_peak_distance,
        max_width_keV=args.max_width,
        max_height_logt=args.max_height,
    )

    # Convert centroids to physical values (matrix time unit = nanoseconds)
    results = analyse_regions(regions, energies, logtimes)

    # Load alpha database
    alpha_db = load_alpha_database(args.alpha_db)

    # Match to database
    identified = identify_nuclei(
        results,
        alpha_db,
        energy_offset_keV=args.energy_offset,
        energy_window_keV=args.energy_window,
        hl_factor=args.hl_factor,
    )

    # Print
    print_results(identified)

    # Plot
    plot_results(
        energies,
        logtimes,
        smooth,
        identified
    )


if __name__ == "__main__":
    main()
