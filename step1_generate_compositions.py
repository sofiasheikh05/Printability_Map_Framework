"""
Step 1: Generate RHEA Compositions using Latin Hypercube Sampling
=================================================================
Generates a diverse set of alloy compositions for ThermoCalc analysis.

USAGE:
    pip install pyDOE2 numpy pandas
    python step1_generate_compositions.py

OUTPUT:
    RHEA.csv - Compositions ready for step2_thermocalc_calculations.py
"""

import numpy as np
import pandas as pd
from datetime import datetime
import argparse

try:
    from pyDOE2 import lhs
    HAS_PYDOE = True
except ImportError:
    HAS_PYDOE = False
    print("Warning: pyDOE2 not installed. Using random sampling instead.")
    print("For better coverage, install pyDOE2: pip install pyDOE2")


# =============================================================================
# CONFIGURATION
# =============================================================================

# Define your element system
ELEMENTS = ['W', 'Ta', 'Mo', 'Nb', 'Zr', 'Ti']

# Composition constraints (atomic %)
MIN_COMPOSITION = 5.0    # Minimum at% for any element
MAX_COMPOSITION = 35.0   # Maximum at% for any element

# Number of compositions to generate
N_SAMPLES = 100

# Output file
OUTPUT_FILE = 'RHEA.csv'

# Random seed for reproducibility
RANDOM_SEED = 42


# =============================================================================
# SAMPLING FUNCTIONS
# =============================================================================

def generate_lhs_compositions(n_samples, elements, min_comp, max_comp, seed=None):
    """
    Generate compositions using Latin Hypercube Sampling.

    LHS provides better coverage of the design space than random sampling
    with fewer samples.

    Parameters:
    -----------
    n_samples : int
        Number of compositions to generate
    elements : list
        List of element symbols
    min_comp : float
        Minimum composition for any element (at%)
    max_comp : float
        Maximum composition for any element (at%)
    seed : int, optional
        Random seed for reproducibility

    Returns:
    --------
    pd.DataFrame
        DataFrame with element columns, each row sums to 100%
    """
    n_elements = len(elements)

    if seed is not None:
        np.random.seed(seed)

    if HAS_PYDOE:
        # Latin Hypercube Sampling (values between 0 and 1)
        lhs_samples = lhs(n_elements, samples=n_samples, criterion='maximin')
    else:
        # Fallback to random sampling
        lhs_samples = np.random.rand(n_samples, n_elements)

    # Scale to composition range
    compositions = min_comp + lhs_samples * (max_comp - min_comp)

    # Normalize each row to sum to 100%
    row_sums = compositions.sum(axis=1, keepdims=True)
    compositions = compositions / row_sums * 100.0

    # Apply constraints after normalization (may need re-normalization)
    # Clip to min/max and re-normalize
    compositions = np.clip(compositions, min_comp, max_comp)
    row_sums = compositions.sum(axis=1, keepdims=True)
    compositions = compositions / row_sums * 100.0

    # Create DataFrame
    df = pd.DataFrame(compositions, columns=elements)

    # Round to reasonable precision
    df = df.round(4)

    # Final normalization to ensure exact 100% sum
    df = df.div(df.sum(axis=1), axis=0) * 100.0
    df = df.round(4)

    return df


def generate_grid_compositions(elements, levels_per_element=5):
    """
    Generate compositions on a regular grid.

    Warning: Grid sampling leads to exponential growth!
    5 elements x 5 levels = 5^5 = 3125 compositions

    Parameters:
    -----------
    elements : list
        List of element symbols
    levels_per_element : int
        Number of levels per element

    Returns:
    --------
    pd.DataFrame
        DataFrame with element columns
    """
    from itertools import product

    n_elements = len(elements)

    # Create levels (e.g., 10, 15, 20, 25, 30 at%)
    levels = np.linspace(10, 30, levels_per_element)

    # Generate all combinations
    all_combos = list(product(levels, repeat=n_elements))

    # Filter to only those that sum close to 100
    valid_combos = []
    for combo in all_combos:
        total = sum(combo)
        if 95 <= total <= 105:  # Allow small tolerance
            # Normalize to exactly 100%
            normalized = [c / total * 100 for c in combo]
            valid_combos.append(normalized)

    df = pd.DataFrame(valid_combos, columns=elements)
    df = df.round(4)

    return df


def generate_equimolar_variations(elements, perturbation=5.0, n_samples=50, seed=None):
    """
    Generate compositions centered around equimolar with perturbations.

    Useful for studying near-equimolar high-entropy alloys.

    Parameters:
    -----------
    elements : list
        List of element symbols
    perturbation : float
        Maximum deviation from equimolar (at%)
    n_samples : int
        Number of compositions to generate
    seed : int, optional
        Random seed

    Returns:
    --------
    pd.DataFrame
        DataFrame with element columns
    """
    n_elements = len(elements)
    equimolar = 100.0 / n_elements

    if seed is not None:
        np.random.seed(seed)

    # Start with equimolar
    compositions = np.ones((n_samples, n_elements)) * equimolar

    # Add random perturbations
    perturbations = np.random.uniform(-perturbation, perturbation, (n_samples, n_elements))
    compositions += perturbations

    # Ensure positive values
    compositions = np.clip(compositions, 1.0, None)

    # Normalize to 100%
    row_sums = compositions.sum(axis=1, keepdims=True)
    compositions = compositions / row_sums * 100.0

    df = pd.DataFrame(compositions, columns=elements)
    df = df.round(4)

    return df


def add_corner_compositions(df, elements, min_val=5.0):
    """
    Add corner compositions (one element dominant) to improve coverage.

    Parameters:
    -----------
    df : pd.DataFrame
        Existing compositions
    elements : list
        List of element symbols
    min_val : float
        Minimum value for non-dominant elements

    Returns:
    --------
    pd.DataFrame
        DataFrame with corner compositions added
    """
    n_elements = len(elements)
    corners = []

    for i, dominant_el in enumerate(elements):
        corner = {}
        remaining = 100.0 - min_val * (n_elements - 1)
        for j, el in enumerate(elements):
            if i == j:
                corner[el] = remaining
            else:
                corner[el] = min_val
        corners.append(corner)

    corner_df = pd.DataFrame(corners)
    return pd.concat([df, corner_df], ignore_index=True)


# =============================================================================
# VALIDATION
# =============================================================================

def validate_compositions(df, elements, min_comp=0.0, max_comp=100.0, tolerance=0.01):
    """
    Validate that compositions are physically reasonable.

    Returns:
    --------
    bool
        True if all compositions are valid
    """
    valid = True

    # Check sum to 100%
    row_sums = df[elements].sum(axis=1)
    if not np.allclose(row_sums, 100.0, atol=tolerance):
        print(f"WARNING: Some rows don't sum to 100%: {row_sums[~np.isclose(row_sums, 100.0)].values}")
        valid = False

    # Check min/max constraints
    if (df[elements] < min_comp - tolerance).any().any():
        print(f"WARNING: Some values below minimum {min_comp}%")
        valid = False

    if (df[elements] > max_comp + tolerance).any().any():
        print(f"WARNING: Some values above maximum {max_comp}%")
        valid = False

    # Check for duplicates
    n_duplicates = df.duplicated(subset=elements).sum()
    if n_duplicates > 0:
        print(f"WARNING: {n_duplicates} duplicate compositions found")

    return valid


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Generate RHEA compositions for ThermoCalc analysis'
    )
    parser.add_argument('-n', '--n_samples', type=int, default=N_SAMPLES,
                        help=f'Number of compositions to generate (default: {N_SAMPLES})')
    parser.add_argument('-o', '--output', type=str, default=OUTPUT_FILE,
                        help=f'Output CSV file (default: {OUTPUT_FILE})')
    parser.add_argument('--min', type=float, default=MIN_COMPOSITION,
                        help=f'Minimum composition %% (default: {MIN_COMPOSITION})')
    parser.add_argument('--max', type=float, default=MAX_COMPOSITION,
                        help=f'Maximum composition %% (default: {MAX_COMPOSITION})')
    parser.add_argument('--seed', type=int, default=RANDOM_SEED,
                        help=f'Random seed (default: {RANDOM_SEED})')
    parser.add_argument('--method', type=str, default='lhs',
                        choices=['lhs', 'equimolar', 'grid'],
                        help='Sampling method (default: lhs)')
    parser.add_argument('--add-corners', action='store_true',
                        help='Add corner compositions (one element dominant)')

    args = parser.parse_args()

    print("=" * 70)
    print("RHEA Composition Generator")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    print(f"Elements: {ELEMENTS}")
    print(f"Method: {args.method}")
    print(f"Samples: {args.n_samples}")
    print(f"Composition range: {args.min}% - {args.max}%")
    print(f"Random seed: {args.seed}")
    print("=" * 70)

    # Generate compositions
    if args.method == 'lhs':
        print("\nUsing Latin Hypercube Sampling...")
        df = generate_lhs_compositions(
            n_samples=args.n_samples,
            elements=ELEMENTS,
            min_comp=args.min,
            max_comp=args.max,
            seed=args.seed
        )
    elif args.method == 'equimolar':
        print("\nUsing equimolar variations...")
        df = generate_equimolar_variations(
            elements=ELEMENTS,
            perturbation=args.max - (100.0 / len(ELEMENTS)),
            n_samples=args.n_samples,
            seed=args.seed
        )
    elif args.method == 'grid':
        print("\nUsing grid sampling...")
        df = generate_grid_compositions(
            elements=ELEMENTS,
            levels_per_element=5
        )
        print(f"Generated {len(df)} grid compositions")

    # Add corner compositions if requested
    if args.add_corners:
        print(f"\nAdding {len(ELEMENTS)} corner compositions...")
        df = add_corner_compositions(df, ELEMENTS, min_val=args.min)

    # Remove duplicates
    n_before = len(df)
    df = df.drop_duplicates(subset=ELEMENTS).reset_index(drop=True)
    n_after = len(df)
    if n_before != n_after:
        print(f"Removed {n_before - n_after} duplicate compositions")

    # Validate
    print("\nValidating compositions...")
    is_valid = validate_compositions(df, ELEMENTS, args.min, args.max)

    if is_valid:
        print("✓ All compositions valid")

    # Summary statistics
    print("\n" + "-" * 40)
    print("Composition Statistics (at%):")
    print("-" * 40)
    print(df[ELEMENTS].describe().round(2))

    # Save
    df.to_csv(args.output, index=False)
    print(f"\n✓ Saved {len(df)} compositions to {args.output}")

    # Show first few
    print("\nFirst 5 compositions:")
    print(df.head().to_string(index=False))

    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    return df


if __name__ == "__main__":
    main()
