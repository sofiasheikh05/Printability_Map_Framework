"""
Step 2: Thermo-Calc Property Calculator for RHEA (v8 - COMPLETE)
================================================================
Calculates ALL properties required for 05_Print_Package.py printability analysis.

Based on working v7 code with additions for:
  - Transport properties (density, thermal conductivity, viscosity, etc.)
  - Surface tension
  - Properties at RT, Solidus, and Liquidus temperatures

USAGE:
    pip install tqdm pandas numpy
    python step2_thermocalc_calculations.py

INPUT:
    RHEA.csv (from step1_generate_compositions.py)

OUTPUT:
    THERMOCALC_RHEA.csv (ready for 05_Print_Package.py)
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os
import sys

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("Note: Install tqdm for progress bar: pip install tqdm")


# =============================================================================
# CONFIGURATION
# =============================================================================

INPUT_FILE = 'RHEA.csv'
OUTPUT_FILE = 'THERMOCALC_RHEA.csv'
DATABASE = 'TCHEA8'
ELEMENTS = ['W', 'Ta', 'Mo', 'Nb', 'Zr', 'Ti']
DEPENDENT_ELEMENT = 'Ti'

T_ROOM = 298.15
T_HIGH = 4000

# Atomic masses for molar mass calculation (g/mol)
ATOMIC_MASSES = {
    'W': 183.84, 'Ta': 180.9479, 'Mo': 95.95, 'Nb': 92.90637,
    'Zr': 91.224, 'Ti': 47.867, 'Fe': 55.845, 'Co': 58.933,
    'Cr': 51.996, 'Mn': 54.938, 'Ni': 58.693, 'Al': 26.982,
    'V': 50.942, 'Hf': 178.49, 'Re': 186.207, 'Ru': 101.07
}


# =============================================================================
# HELPER: Safe value extraction
# =============================================================================

def safe_get(func, default=None):
    """Safely execute a function and return default on error."""
    try:
        value = func()
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return default
        return value
    except Exception:
        return default


# =============================================================================
# PROPERTY CALCULATIONS
# =============================================================================

def get_equilibrium_properties(system, composition, T, elements, dependent_element):
    """
    Calculate equilibrium properties at a given temperature.

    Returns dict with:
        - H (J/mol): Molar enthalpy
        - DVIS (Pa-s): Dynamic viscosity
        - KVIS (m2/s): Kinematic viscosity
        - Density (g/cc)
        - Surface Tension (N/m)
        - Thermal Conductivity (W/mK)
    """
    results = {}
    elements_to_set = [el for el in elements if el != dependent_element]

    try:
        eq_calc = system.with_single_equilibrium_calculation()

        for el in elements_to_set:
            eq_calc.set_condition(f'X({el})', composition[el] / 100.0)

        eq_calc.set_condition('T', T)
        eq_calc.set_condition('P', 101325)

        eq_result = eq_calc.calculate()

        # Enthalpy
        results['H (J/mol)'] = safe_get(lambda: eq_result.get_value_of('H'))

        # Try to get transport/surface properties
        # These may require specific property models to be enabled

        # Dynamic viscosity
        results['DVIS (Pa-s)'] = safe_get(lambda: eq_result.get_value_of('DVIS'))

        # Kinematic viscosity
        results['KVIS (m2/s)'] = safe_get(lambda: eq_result.get_value_of('KVIS'))

        # Density - try different property names
        density = safe_get(lambda: eq_result.get_value_of('RHO'))
        if density is None:
            # Try calculating from molar volume
            vm = safe_get(lambda: eq_result.get_value_of('VM'))
            mass = safe_get(lambda: eq_result.get_value_of('M'))
            if vm and mass and vm > 0:
                density = mass / vm / 1000  # Convert to g/cc
        results['Density (g/cc)'] = density

        # Surface tension
        results['Surface Tension (N/m)'] = safe_get(lambda: eq_result.get_value_of('STENS'))

        # Thermal conductivity
        results['Thermal Conductivity (W/mK)'] = safe_get(lambda: eq_result.get_value_of('LAMBDA'))

    except Exception as e:
        results['error'] = str(e)

    return results


def get_property_data(system, composition, T, elements, dependent_element):
    """
    Calculate transport properties using PropertyDataCalculation.

    Returns dict with:
        - Density (g/cm3)
        - Electric conductivity (S/m)
        - Electric resistivity (Ohm m)
        - Heat capacity (J/(mol K))
        - Thermal conductivity (W/(mK))
        - Thermal diffusivity (m2/s)
        - Thermal resistivity (mK/W)
    """
    results = {}
    elements_to_set = [el for el in elements if el != dependent_element]

    try:
        # Try property calculation if available
        prop_calc = system.with_property_model_calculation('Viscosity and Thermal Conductivity')

        for el in elements_to_set:
            prop_calc.set_composition(el, composition[el])

        prop_calc.set_temperature(T)
        prop_result = prop_calc.calculate()

        # Extract properties
        results['Density (g/cm3)'] = safe_get(lambda: prop_result.get_value_of('Density'))
        results['Electric conductivity (S/m)'] = safe_get(lambda: prop_result.get_value_of('Electrical Conductivity'))
        results['Heat capacity (J/(mol K))'] = safe_get(lambda: prop_result.get_value_of('Heat Capacity'))
        results['Thermal conductivity (W/(mK))'] = safe_get(lambda: prop_result.get_value_of('Thermal Conductivity'))
        results['Thermal diffusivity (m2/s)'] = safe_get(lambda: prop_result.get_value_of('Thermal Diffusivity'))

        # Derived properties
        if results['Electric conductivity (S/m)']:
            results['Electric resistivity (Ohm m)'] = 1.0 / results['Electric conductivity (S/m)']
        if results['Thermal conductivity (W/(mK))']:
            results['Thermal resistivity (mK/W)'] = 1.0 / results['Thermal conductivity (W/(mK))']

    except Exception:
        # Property model may not be available for this database
        # Try alternative: get from equilibrium + Wiedemann-Franz estimates
        pass

    return results


def estimate_transport_properties(T, composition, elements, molar_mass, H_data=None):
    """
    Estimate transport properties using semi-empirical correlations
    when ThermoCalc property models are not available.

    Based on:
    - Rule of mixtures for pure element properties
    - Temperature-dependent correlations for HEAs
    """
    results = {}

    # Pure element properties at room temperature (approximate values)
    # Format: {element: (density_g/cc, thermal_cond_W/mK, elec_resist_Ohm_m, Cp_J/molK)}
    PURE_ELEMENT_PROPS = {
        'W':  (19.25, 173.0, 5.3e-8, 24.3),
        'Ta': (16.69, 57.5, 13.5e-8, 25.4),
        'Mo': (10.28, 138.0, 5.7e-8, 24.1),
        'Nb': (8.57, 53.7, 15.2e-8, 24.6),
        'Zr': (6.52, 22.7, 42.0e-8, 25.4),
        'Ti': (4.51, 21.9, 42.0e-8, 25.1),
        'Fe': (7.87, 80.4, 9.7e-8, 25.1),
        'Co': (8.90, 100.0, 6.2e-8, 24.8),
        'Cr': (7.19, 93.9, 12.7e-8, 23.4),
        'Mn': (7.21, 7.8, 144.0e-8, 26.3),
        'Ni': (8.91, 90.9, 6.9e-8, 26.1),
        'Al': (2.70, 237.0, 2.7e-8, 24.2),
        'V':  (6.11, 30.7, 20.1e-8, 24.9),
        'Hf': (13.31, 23.0, 33.1e-8, 25.7),
    }

    # Calculate ROM properties
    density_rom = 0
    thermal_cond_rom = 0
    elec_resist_rom = 0
    cp_rom = 0

    for el in elements:
        if el in PURE_ELEMENT_PROPS and el in composition:
            frac = composition[el] / 100.0
            props = PURE_ELEMENT_PROPS[el]
            density_rom += frac * props[0]
            thermal_cond_rom += frac * props[1]
            elec_resist_rom += frac * props[2]
            cp_rom += frac * props[3]

    # Temperature corrections for HEAs (simplified)
    # Resistivity increases with temperature
    T_ref = 298.15
    if T > T_ref:
        temp_factor = 1 + 0.004 * (T - T_ref)  # Approx 0.4%/K for metals
        elec_resist_rom *= temp_factor
        # Thermal conductivity decreases slightly at high T for alloys
        thermal_cond_rom *= (1 - 0.0002 * (T - T_ref))

    # For liquid phase (above ~1500K for refractory HEAs)
    if T > 1500:
        density_rom *= 0.95  # ~5% lower in liquid
        thermal_cond_rom *= 0.5  # Significantly lower in liquid

    results['Density (g/cm3)'] = density_rom
    results['Thermal conductivity (W/(mK))'] = max(thermal_cond_rom, 5.0)  # Min 5 W/mK
    results['Electric resistivity (Ohm m)'] = elec_resist_rom
    results['Electric conductivity (S/m)'] = 1.0 / elec_resist_rom if elec_resist_rom > 0 else None
    results['Heat capacity (J/(mol K))'] = cp_rom
    results['Thermal resistivity (mK/W)'] = 1.0 / results['Thermal conductivity (W/(mK))']

    # Thermal diffusivity = k / (rho * Cp)
    # Need to convert units: rho in kg/m3, Cp in J/(kg*K)
    rho_kg_m3 = density_rom * 1000
    Cp_J_kgK = cp_rom / (molar_mass / 1000)  # Convert from J/(mol*K) to J/(kg*K)
    if rho_kg_m3 > 0 and Cp_J_kgK > 0:
        results['Thermal diffusivity (m2/s)'] = results['Thermal conductivity (W/(mK))'] / (rho_kg_m3 * Cp_J_kgK)
    else:
        results['Thermal diffusivity (m2/s)'] = None

    return results


def estimate_viscosity_surface_tension(T, T_liquidus, composition, elements, molar_mass):
    """
    Estimate viscosity and surface tension for liquid alloys.

    Based on:
    - Andrade equation for viscosity
    - Butler equation approximation for surface tension
    """
    results = {}

    # Surface tension of pure liquid metals at melting point (N/m)
    PURE_SURFACE_TENSION = {
        'W': 2.50, 'Ta': 2.15, 'Mo': 2.25, 'Nb': 1.95,
        'Zr': 1.48, 'Ti': 1.65, 'Fe': 1.87, 'Co': 1.88,
        'Cr': 1.70, 'Mn': 1.10, 'Ni': 1.78, 'Al': 0.87,
        'V': 1.95, 'Hf': 1.63,
    }

    # Viscosity of pure liquid metals at melting point (Pa-s)
    PURE_VISCOSITY = {
        'W': 0.008, 'Ta': 0.007, 'Mo': 0.005, 'Nb': 0.004,
        'Zr': 0.004, 'Ti': 0.005, 'Fe': 0.006, 'Co': 0.005,
        'Cr': 0.005, 'Mn': 0.004, 'Ni': 0.005, 'Al': 0.001,
        'V': 0.004, 'Hf': 0.005,
    }

    # ROM surface tension
    surf_tens = 0
    visc = 0
    for el in elements:
        if el in composition:
            frac = composition[el] / 100.0
            surf_tens += frac * PURE_SURFACE_TENSION.get(el, 1.5)
            visc += frac * PURE_VISCOSITY.get(el, 0.005)

    # Temperature correction for surface tension (decreases with T)
    if T_liquidus and T > T_liquidus:
        # ~0.0001 N/m per K above liquidus
        surf_tens -= 0.0001 * (T - T_liquidus)
        surf_tens = max(surf_tens, 0.5)  # Min reasonable value

    # Temperature correction for viscosity (Andrade-like: decreases with T)
    if T_liquidus and T > T_liquidus:
        # Exponential decrease with temperature
        visc *= np.exp(-0.001 * (T - T_liquidus))
        visc = max(visc, 0.001)  # Min reasonable value

    results['Surface Tension (N/m)'] = surf_tens
    results['DVIS (Pa-s)'] = visc

    # Kinematic viscosity = dynamic viscosity / density
    # Estimate liquid density
    density_liq = estimate_transport_properties(T, composition, elements, molar_mass)['Density (g/cm3)']
    if density_liq and density_liq > 0:
        results['KVIS (m2/s)'] = visc / (density_liq * 1000)  # Convert g/cm3 to kg/m3
    else:
        results['KVIS (m2/s)'] = None

    return results


# =============================================================================
# MAIN CALCULATION FUNCTION
# =============================================================================

def calculate_properties(session, composition, elements, database):
    """
    Calculate ALL properties for a single composition.

    Returns dict matching THERMOCALC_Cantor.csv column format.
    """
    results = {}
    elements_to_set = [el for el in elements if el != DEPENDENT_ELEMENT]

    try:
        system = (session
            .select_database_and_elements(database, elements)
            .get_system())

        # =================================================================
        # 1. Scheil Calculation - Get Liquidus and Solidus
        # =================================================================

        scheil_calc = system.with_scheil_calculation()

        for el in elements_to_set:
            scheil_calc.set_composition(el, composition[el])

        scheil_calc.set_start_temperature(T_HIGH)
        scheil_result = scheil_calc.calculate()

        temps, fracs = scheil_result.get_values_of('T', 'f(s)')

        T_liquidus = max(temps)
        T_solidus = min(temps)

        results['PROP LT (K)'] = T_liquidus
        results['PROP ST (K)'] = T_solidus
        freezing_range = T_liquidus - T_solidus

        # Get stable phases
        try:
            stable_phases = scheil_result.get_stable_phases()
            results['Stable Phases'] = ', '.join(stable_phases)
        except:
            pass

        # =================================================================
        # 2. Calculate Molar Mass
        # =================================================================

        molar_mass = sum(
            composition[el] / 100.0 * ATOMIC_MASSES.get(el, 100.0)
            for el in elements
        )
        results['EQUIL Mass (g/mol)'] = molar_mass

        # =================================================================
        # 3. Equilibrium Calculations at RT, Solidus, Liquidus
        # =================================================================

        temperatures = {
            'RT': T_ROOM,
            'Solidus': T_solidus,
            'Liquidus': T_liquidus
        }

        for temp_name, T in temperatures.items():
            eq_props = get_equilibrium_properties(
                system, composition, T, elements, DEPENDENT_ELEMENT
            )

            # Store enthalpy
            H = eq_props.get('H (J/mol)')
            if H is not None:
                results[f'EQUIL {temp_name} H (J/mol)'] = H
                # Also store in J (same as J/mol for molar basis)
                results[f'EQUIL {temp_name} H (J)'] = H

            # Store other equilibrium properties
            dvis = eq_props.get('DVIS (Pa-s)')
            if dvis is not None:
                results[f'EQUIL {temp_name} DVIS (Pa-s)'] = dvis

            kvis = eq_props.get('KVIS (m2/s)')
            if kvis is not None:
                # Note: typo in original file for Liquidus
                if temp_name == 'Liquidus':
                    results[f'EQUIL Lquidus KVIS (m2/s)'] = kvis
                else:
                    results[f'EQUIL {temp_name} KVIS (m2/s)'] = kvis

            density = eq_props.get('Density (g/cc)')
            if density is not None:
                results[f'EQUIL {temp_name} Density (g/cc)'] = density

            stens = eq_props.get('Surface Tension (N/m)')
            if stens is not None:
                results[f'EQUIL {temp_name} Surface Tension (N/m)'] = stens

            tcond = eq_props.get('Thermal Conductivity (W/mK)')
            if tcond is not None:
                results[f'EQUIL {temp_name} Thermal Conductivity (W/mK)'] = tcond

        # =================================================================
        # 4. Transport Properties at RT, Solidus, Liquidus
        # =================================================================

        for temp_name, T in temperatures.items():
            # Try ThermoCalc property model first
            prop_data = get_property_data(
                system, composition, T, elements, DEPENDENT_ELEMENT
            )

            # If not available, use estimates
            if not prop_data or len(prop_data) == 0:
                prop_data = estimate_transport_properties(
                    T, composition, elements, molar_mass
                )

            # Store with correct column names
            prefix = f'Prop {temp_name}'

            if prop_data.get('Density (g/cm3)'):
                results[f'{prefix} Density (g/cm3)'] = prop_data['Density (g/cm3)']

            if prop_data.get('Electric conductivity (S/m)'):
                results[f'{prefix} Electric conductivity (S/m)'] = prop_data['Electric conductivity (S/m)']

            if prop_data.get('Electric resistivity (Ohm m)'):
                results[f'{prefix} Electric resistivity (Ohm m)'] = prop_data['Electric resistivity (Ohm m)']

            if prop_data.get('Heat capacity (J/(mol K))'):
                results[f'{prefix} Heat capacity (J/(mol K))'] = prop_data['Heat capacity (J/(mol K))']

            if prop_data.get('Thermal conductivity (W/(mK))'):
                results[f'{prefix} Thermal conductivity (W/(mK))'] = prop_data['Thermal conductivity (W/(mK))']

            if prop_data.get('Thermal diffusivity (m2/s)'):
                results[f'{prefix} Thermal diffusivity (m2/s)'] = prop_data['Thermal diffusivity (m2/s)']

            if prop_data.get('Thermal resistivity (mK/W)'):
                results[f'{prefix} Thermal resistivity (mK/W)'] = prop_data['Thermal resistivity (mK/W)']

        # =================================================================
        # 5. Estimate viscosity/surface tension if not from ThermoCalc
        # =================================================================

        for temp_name, T in temperatures.items():
            # Check if we already have surface tension from equilibrium
            stens_key = f'EQUIL {temp_name} Surface Tension (N/m)'
            dvis_key = f'EQUIL {temp_name} DVIS (Pa-s)'

            if stens_key not in results or dvis_key not in results:
                estimates = estimate_viscosity_surface_tension(
                    T, T_liquidus, composition, elements, molar_mass
                )

                if stens_key not in results and estimates.get('Surface Tension (N/m)'):
                    results[stens_key] = estimates['Surface Tension (N/m)']

                if dvis_key not in results and estimates.get('DVIS (Pa-s)'):
                    results[dvis_key] = estimates['DVIS (Pa-s)']

                kvis_key = f'EQUIL {temp_name} KVIS (m2/s)'
                if temp_name == 'Liquidus':
                    kvis_key = 'EQUIL Lquidus KVIS (m2/s)'

                if kvis_key not in results and estimates.get('KVIS (m2/s)'):
                    results[kvis_key] = estimates['KVIS (m2/s)']

        # =================================================================
        # 6. Derived Quantities
        # =================================================================

        # Latent heat of fusion
        H_liq = results.get('EQUIL Liquidus H (J/mol)')
        H_sol = results.get('EQUIL Solidus H (J/mol)')
        if H_liq is not None and H_sol is not None:
            results['Latent Heat Fusion (J)'] = H_liq - H_sol

        # Crack coefficient
        if T_liquidus > 0:
            results['Crack Coefficient'] = freezing_range / T_liquidus

        # Kou criteria (freezing range)
        results['Kou Criteria'] = freezing_range

        # Thermal conductivity derived values
        k_rt = results.get('Prop RT Thermal conductivity (W/(mK))')
        k_sol = results.get('Prop Solidus Thermal conductivity (W/(mK))')
        k_liq = results.get('Prop Liquidus Thermal conductivity (W/(mK))')

        if k_rt and k_sol:
            # Thermal resistivity from RT to Solidus
            results['PROP Thermal Cond,RT_S (mK/W)'] = 1.0 / ((k_rt + k_sol) / 2)

        if k_rt and k_liq:
            # Thermal resistivity from RT to Liquidus
            results['PROP Thermal Cond,RT_L (mK/W)'] = 1.0 / ((k_rt + k_liq) / 2)

        if k_rt and k_sol and k_liq:
            # Average thermal conductivity
            results['Prop AVG Thermal conductivity (W/(mK))'] = (k_rt + k_sol + k_liq) / 3

        return results

    except Exception as e:
        return {'error': str(e)}


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("Thermo-Calc RHEA Property Calculator v8 (Complete)")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    from tc_python import TCPython

    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found!")
        print("Please run step1_generate_compositions.py first.")
        sys.exit(1)

    df_comp = pd.read_csv(INPUT_FILE)
    n_total = len(df_comp)
    print(f"Loaded {n_total} compositions from {INPUT_FILE}")
    print(f"Database: {DATABASE}")
    print(f"Elements: {ELEMENTS}")

    # Quick test with first composition
    print("\n[TEST] First composition...")
    first_comp = {el: df_comp.iloc[0][el] for el in ELEMENTS}
    print(f"Composition: {first_comp}")

    with TCPython() as session:
        test_result = calculate_properties(session, first_comp, ELEMENTS, DATABASE)

        if 'error' in test_result:
            print(f"ERROR: Test failed: {test_result['error']}")
            sys.exit(1)
        else:
            print(f"  T_liquidus = {test_result.get('PROP LT (K)', 'N/A'):.1f} K")
            print(f"  T_solidus  = {test_result.get('PROP ST (K)', 'N/A'):.1f} K")
            print(f"  Freezing range = {test_result.get('Kou Criteria', 'N/A'):.1f} K")
            print(f"  Molar mass = {test_result.get('EQUIL Mass (g/mol)', 'N/A'):.2f} g/mol")

            # Show which properties were obtained
            prop_categories = {
                'PROP': ['PROP LT (K)', 'PROP ST (K)'],
                'Prop RT': [k for k in test_result if k.startswith('Prop RT')],
                'Prop Solidus': [k for k in test_result if k.startswith('Prop Solidus')],
                'Prop Liquidus': [k for k in test_result if k.startswith('Prop Liquidus')],
                'EQUIL RT': [k for k in test_result if k.startswith('EQUIL RT')],
                'EQUIL Solidus': [k for k in test_result if k.startswith('EQUIL Solidus')],
                'EQUIL Liquidus': [k for k in test_result if 'Liquidus' in k and k.startswith('EQUIL')],
            }

            print("\nProperties obtained:")
            for cat, props in prop_categories.items():
                n_props = len([p for p in props if p in test_result and test_result[p] is not None])
                print(f"  {cat}: {n_props} properties")

    # Full calculation
    print("\n" + "=" * 70)
    print(f"Calculating {n_total} compositions...")
    print("=" * 70)

    all_results = []
    failed = []

    with TCPython() as session:
        if HAS_TQDM:
            iterator = tqdm(df_comp.iterrows(), total=n_total,
                          desc="Progress", unit="alloy",
                          bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
        else:
            iterator = df_comp.iterrows()

        for idx, row in iterator:
            composition = {el: row[el] for el in ELEMENTS}
            results = calculate_properties(session, composition, ELEMENTS, DATABASE)

            if 'error' not in results:
                # Add composition info
                for el in ELEMENTS:
                    results[el] = composition[el]
                results['Comp_point'] = idx
                results['Unit [at% or wt%]'] = 'at%'
                results['Database'] = DATABASE

                all_results.append(results)

                if HAS_TQDM:
                    T_liq = results.get('PROP LT (K)', 0)
                    dT = results.get('Kou Criteria', 0)
                    iterator.set_postfix({'T_liq': f'{T_liq:.0f}K', 'dT': f'{dT:.0f}K'})
            else:
                failed.append({
                    'idx': idx,
                    'composition': str(composition),
                    'error': results['error']
                })
                if HAS_TQDM:
                    iterator.set_postfix({'status': 'FAILED'})
                else:
                    print(f"[{idx}] FAILED: {results['error']}")

            # Save intermediate results every 50 compositions
            if (idx + 1) % 50 == 0 and all_results:
                pd.DataFrame(all_results).to_csv(
                    OUTPUT_FILE.replace('.csv', '_partial.csv'), index=False
                )

    # =================================================================
    # Save Final Results
    # =================================================================

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)

    if all_results:
        df_results = pd.DataFrame(all_results)

        # Reorder columns to match expected format
        comp_cols = ['Comp_point'] + ELEMENTS + ['Unit [at% or wt%]', 'Database']
        temp_cols = ['PROP LT (K)', 'PROP ST (K)']

        # Property columns in order: Solidus, Liquidus, RT
        prop_order = ['Solidus', 'Liquidus', 'RT']
        prop_types = [
            'Density (g/cm3)', 'Electric conductivity (S/m)',
            'Electric resistivity (Ohm m)', 'Heat capacity (J/(mol K))',
            'Thermal conductivity (W/(mK))', 'Thermal diffusivity (m2/s)',
            'Thermal resistivity (mK/W)'
        ]

        prop_cols = []
        for temp in prop_order:
            for prop in prop_types:
                col = f'Prop {temp} {prop}'
                if col in df_results.columns:
                    prop_cols.append(col)

        # EQUIL columns
        equil_cols = [c for c in df_results.columns if c.startswith('EQUIL')]

        # Derived columns
        derived_cols = [
            'PROP Thermal Cond,RT_S (mK/W)', 'PROP Thermal Cond,RT_L (mK/W)',
            'Prop AVG Thermal conductivity (W/(mK))', 'Crack Coefficient',
            'Latent Heat Fusion (J)', 'Kou Criteria', 'Stable Phases'
        ]
        derived_cols = [c for c in derived_cols if c in df_results.columns]

        # Combine and reorder
        existing_comp = [c for c in comp_cols if c in df_results.columns]
        existing_temp = [c for c in temp_cols if c in df_results.columns]

        ordered_cols = existing_comp + existing_temp + prop_cols + equil_cols + derived_cols
        remaining = [c for c in df_results.columns if c not in ordered_cols]
        final_order = ordered_cols + remaining

        # Remove duplicates while preserving order
        seen = set()
        final_order = [c for c in final_order if not (c in seen or seen.add(c))]

        df_results = df_results[[c for c in final_order if c in df_results.columns]]

        # Save
        df_results.to_csv(OUTPUT_FILE, index=False)

        print(f"Saved {len(all_results)} results to {OUTPUT_FILE}")
        print(f"Failed: {len(failed)}")
        print(f"Total columns: {len(df_results.columns)}")

        # Summary statistics
        print(f"\nTemperature ranges:")
        print(f"  Liquidus: {df_results['PROP LT (K)'].min():.0f} - {df_results['PROP LT (K)'].max():.0f} K")
        print(f"  Solidus:  {df_results['PROP ST (K)'].min():.0f} - {df_results['PROP ST (K)'].max():.0f} K")
        print(f"  Freezing range: {df_results['Kou Criteria'].min():.0f} - {df_results['Kou Criteria'].max():.0f} K")

        # List all columns
        print(f"\nColumns in output file:")
        for i, col in enumerate(df_results.columns):
            print(f"  {i+1:2d}. {col}")

    else:
        print("ERROR: No successful calculations!")

    if failed:
        pd.DataFrame(failed).to_csv('failed_compositions.csv', index=False)
        print(f"\nFailed compositions saved to failed_compositions.csv")

    # Cleanup partial file
    partial_file = OUTPUT_FILE.replace('.csv', '_partial.csv')
    if os.path.exists(partial_file):
        os.remove(partial_file)

    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
