import numpy as np
from itertools import combinations

# Reference order from bluest to reddest for bands
reference_order = ['u', 'B', 'g', 'V', 'r', 'i', 'Y', 'J', 'H']

def find_similar_phases(ref_phases, target_phases, tolerance=1.0):
    """
    Find pairs of similar phases between reference and target data.
    Ensures only one target point is matched to any given reference point.
    Returns indices for both reference and target arrays.
    """
    ref_indices = []
    target_indices = []
    used_target_indices = set()  # Track which target indices have been used
    
    for i, ref_phase in enumerate(ref_phases):
        # Find closest target phase within tolerance
        phase_diffs = np.abs(target_phases - ref_phase)
        
        # Sort by distance to find the closest available target
        sorted_indices = np.argsort(phase_diffs)
        
        for closest_idx in sorted_indices:
            # Check if this target index is within tolerance and hasn't been used
            if (phase_diffs[closest_idx] <= tolerance and 
                closest_idx not in used_target_indices):
                ref_indices.append(i)
                target_indices.append(closest_idx)
                used_target_indices.add(closest_idx)
                break  # Found a match, move to next reference point
    
    return np.array(ref_indices), np.array(target_indices)

def sort_bands_by_wavelength(bands):
    """
    Sort a list of optical filters from bluest to reddest wavelength.
    Only works for filters used in Stritzinger et al. 2018 color templates
    
    Parameters:
    -----------
    bands : list
        List of filter names to sort
        
    Returns:
    --------
    list
        Sorted list of filters from bluest to reddest
    """
    
    
    # Create a mapping from band name to its position in the reference order
    order_map = {band: i for i, band in enumerate(reference_order)}
    
    # Sort the input bands using the reference order
        # Bands not in reference will be placed at the end
    return sorted(bands, key=lambda band: order_map.get(band, float('inf')))


def get_color_names(bands):
    """
    Generate all valid color differences from a list of bands.
    
    Parameters:
    -----------
    bands : list
        List of filter names
        
    Returns:
    --------
    list of strings with f'{bluer_band}-{redder_band}'
    """
    
    # Generate all combinations of 2 bands
    color_differences = []
    for band1, band2 in combinations(bands, 2):

        bluer_band, redder_band = sort_bands_by_wavelength([band1, band2])

        color_name = f"{bluer_band}-{redder_band}"
        if color_name not in color_differences:
            color_differences.append((bluer_band, redder_band, color_name))

    return color_differences