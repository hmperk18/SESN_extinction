import numpy as np
import pandas as pd
from astropy.io import ascii
from astropy.table import Table
from astropy.time import Time
from scipy.optimize import minimize
from scipy.interpolate import interp1d

from helper import find_similar_phases, get_color_names, reference_order

class Spectrum:
    def __init__(self, data, obs_date):
        """
        Initialize the Spectrum object.

        Args:
            data (pd.DataFrame): The spectral data with columns 'wave' and 'flux'.
                'wave' in Angstrom, 'flux' in erg/s/cm^2/Angstrom.
            obs_date (str or Time): The observation date of the spectrum.
        """
        self.data = data
        self.obs_date = Time(obs_date)
        self.phase = {}

    def add_phase_rel_to_band(self, band, band_peak):
        """
        Add a phase to the spectrum.

        Args:
            band (str or list[str]): The name of the band.
            band_peak (float or list[float]): MJD of band's maximum light.
        """
        if isinstance(band, list):
            for b, bp in zip(band, band_peak):
                self.phase[b] = self.obs_date.mjd - bp
        else:
            self.phase[band] = self.obs_date.mjd - band_peak


    def SyntheticPhotomQuick(self, response, dereddened_flux=None):
        '''
        Calculates quick synthetic photom on an input spectrum. 
        Quick = not properly zeropointed, so this is mostly useful for calculated how much a spectral 
            change would impact a magnitude (e.g. reddening coefficients)
        
        Args:
            response: Astropy Table with two columns with wave/response of filter.
            dereddened_flux: Optional dereddened flux array to use instead of the original flux.
        note: from https://github.com/charliekilpatrick/progenitors/tree/main/extinction
        '''

        #Interpolate spectrum and response to save wavelengths:
        wave = self.data['wave']

        if dereddened_flux is not None:
            flux = dereddened_flux
        else:
            flux = self.data['flux']

        response2 = np.interp(wave, response['col1'], response['col2'], left=0.0, right=0.0)
        flux_int = np.trapz(flux * response2, x=wave) / np.trapz(response2, x=wave)
        mag = -2.5 * np.log10(flux_int) + 25.
        return mag
    
    def Cardelli(self, Av, Rv):
        '''
        Will de-redden an input spectrum based on the Cardelli law:
        
        Args:
            Av:
            Rv:

        Returns: de-reddened flux array in same units as input

        Note: from https://github.com/charliekilpatrick/progenitors/tree/main/extinction
            this extinction model is what is assumed for the Stritzinger et al. 2018 paper
        '''
        wave = self.data['wave']
        flux = self.data['flux']

        wave_micron=wave*1.0e-4
        wave_inverse=1.0/wave_micron

        A_lambda=np.zeros(len(wave))
        ax=np.zeros(len(wave))
        bx=np.zeros(len(wave))
        
        for i in range(len(wave)):
            if((wave_inverse[i] > 0.3) and (wave_inverse[i] < 1.1)):
                ax[i]=0.574*wave_inverse[i]**1.61
                bx[i]=-0.527*wave_inverse[i]**1.61
            if((wave_inverse[i] > 1.1) and (wave_inverse[i] < 3.3)):
                y=wave_inverse[i] - 1.82
                ax[i]=1+ 0.17699*y - 0.50447*y**2. - 0.02427*y**3.+0.72085*y**4.+0.01979*y**5.-0.77530*y**6.+0.32999*y**7.
                bx[i]=1.41338*y+2.28305*y**2.+1.07233*y**3.-5.38434*y**4.-0.62251*y**5.+5.30260*y**6.-2.09002*y**7.
            if((wave_inverse[i] > 3.3) and (wave_inverse[i] < 8.0)):
                if(wave_inverse[i] > 5.9):
                    Fa=-0.04473*(wave_inverse[i] - 5.9)**2.-0.009779*(wave_inverse[i]-5.9)**3.
                    Fb=0.2130*(wave_inverse[i] - 5.9)**2. +0.1207*(wave_inverse[i] -5.9)**3.
                else:
                    Fa = 0.0
                    Fb = 0.0

                ax[i]=1.752 - 0.316*wave_inverse[i]-0.104/((wave_inverse[i]-4.67)**2.+0.341) +Fa
                bx[i]=-3.090+1.825*wave_inverse[i]+1.206/((wave_inverse[i] - 4.62)**2.+0.263) +Fb

        A_lambda=(ax+bx/Rv)*Av

        return flux*10.**(0.4*A_lambda)

    def get_correction(self, Av, Rv, response):
        '''
        Get the correction to a magnitude from an extinction law and filter response.

        Args:
            Av:
            Rv:
            response: Astropy Table with two columns with wave/response of filter.
        Returns:
            The correction to the magnitude from the extinction law and filter response.
        '''

        # observed magnitude
        mag1 =  self.SyntheticPhotomQuick(response)
        
        # de-reddened magnitude via Cardelli reddening law
        spec2_flux = self.Cardelli(Av, Rv)
        mag2 = self.SyntheticPhotomQuick(response, dereddened_flux=spec2_flux)

        # the correction
        return mag1 - mag2

class Photometry:
    def __init__(self, data):
        """
        Initialize the Photometry object.

        Args:
            data (pd.DataFrame): The photometric data with at least columns 'mjd', 'band', 'magnitude', and 'magnitude_error'.
        """
        self.data = data
        self.color_data = None
        self.peak_phases = {}
        self.coeffs = {}

    def get_reference_phase(self, time_range=(None, None)):
        '''
        Get the MJD of peak in each band of the photometric data

        Args:
            time_range: tuple of (mjd_start, mjd_end) to limit the data

        Returns:
            Dictionary with band names as keys and peak MJD as values.
        '''
        # for each band, get the MJD of maximum light
        for band in self.data['band'].unique():
            band_data = self.data[self.data['band'] == band]
            
            if time_range[0] is not None and time_range[1] is not None:
                mjd_start, mjd_end = time_range
                band_data = band_data[(band_data['mjd'] >= mjd_start) & (band_data['mjd'] <= mjd_end)]

            # Fit a polynomial to the magnitude data (note: magnitudes are inverted, so minimum = peak brightness)
            coeffs = np.polyfit(band_data['mjd'], band_data['magnitude'], deg=3)
            
            # get the roots of the derivative
            poly = np.poly1d(coeffs)
            poly_derivative = np.polyder(poly)
            roots = np.roots(poly_derivative)
            
            # Filter for real roots within the data range
            real_roots = roots[np.isreal(roots)].real
            valid_roots = real_roots[
                (real_roots >= band_data['mjd'].min()) & 
                (real_roots <= band_data['mjd'].max())
            ]
            # Find which has minimum magnitude (maximum brightness)
            if len(valid_roots) > 0:
                magnitudes_at_root = [poly(r) for r in valid_roots]
                root_peak = valid_roots[np.argmin(magnitudes_at_root)]
            else:
                # If no valid critical points, use the point with minimum magnitude in data
                print("warning: no valid roots found - look into that")
                root_peak = band_data.loc[band_data['magnitude'].idxmin(), 'mjd']
            self.peak_phases[band] = root_peak
            self.coeffs[band] = coeffs

        return self.peak_phases


    # TODO: look how I did the calculation for LAISS AGN colors 
        # i had to interpolate and then find the error
    def calculate_color(self, band1, band2):
        """
        Get the color

        Args:
            band1: The bluer band for the color (e.g., 'g').
            band2: The redder band for the color (e.g., 'r').

        Returns:
            Data frame with columns 'mjd', 'color', and 'color_error'
        """

        band1_data = self.data[self.data['band'] == band1]
        band2_data = self.data[self.data['band'] == band2]

        # find similar phases of observations
        if len(band1_data['mjd']) <= len(band2_data['mjd']):
            # if band 1 has fewer obs, then it is the reference times
            ref_idx, target_idx = find_similar_phases(band1_data['mjd'].values, band2_data['mjd'].values, tolerance=1.0)
            band1_data = band1_data.iloc[ref_idx]
            band2_data = band2_data.iloc[target_idx]
        else:
            ref_idx, target_idx = find_similar_phases(band2_data['mjd'].values, band1_data['mjd'].values, tolerance=1.0)
            band1_data = band1_data.iloc[target_idx]
            band2_data = band2_data.iloc[ref_idx]

        # compute color and error
        color = band1_data['magnitude'].values - band2_data['magnitude'].values
        color_error = np.sqrt(band1_data['magnitude_error'].values**2 + band2_data['magnitude_error'].values**2)
        mjd = np.mean([band1_data['mjd'].values, band2_data['mjd'].values], axis=0)

        return pd.DataFrame({'mjd': mjd, 'color_mag': color, 'color_error': color_error})

    def get_color(self, select_colors=None, select_bands=None):
        """
        Get the color data frame for the photometry.

        Args:
            select_colors: Optional list of color names (e.g., ['g-r', 'r-i']) to calculate. 
                If None, will calculate all possible colors from the bands in the data.
            select_bands: Optional list of bands to use for calculating colors. 
                If None, will use all bands in the data. Only used if select_colors is None

        """

        # if we already have the color df, then return that
        if self.color_data is not None:
            return self.color_data
        
        # get colors requested
            # if no colors or filters requested, compute from all bands
        if select_colors is None:
            if select_bands is None:
                select_bands = self.data['band'].unique()

            select_colors = get_color_names(select_bands)

        for band1, band2, color_name in select_colors:
            color_df = self.calculate_color(band1, band2)
            color_df['color_name'] = color_name
            if self.color_data is None:
                self.color_data = color_df
            else:
                self.color_data = pd.concat([self.color_data, color_df], ignore_index=True)


class ColorTemplate:
    def __init__(self, data, color_name):
        """
        Initialize the ColorTemplate object.

        Args:
            data (pd.DataFrame): The color template data with columns 't{band}', 'color', and 'color_error'.
                Assumes the templates are in the same format as Charlie's work

        Attributes:
            data (pd.DataFrame): The color template data.
            color_name (str): The name of the color (e.g., 'g-r').
            reference_band (str): The reference band for the color (e.g., 'g' for 'g-r').
            phase_mask (pd.Series): A boolean mask for the phases within the template range.
        """
        self.data = data
        self.color_name = color_name
        self.reference_band = data.colnames[0][1]

        # rename t{band} to phase
        self.data.rename_column(f't{self.reference_band}', 'phase')
        self.data.rename_column(f'uncertainty', 'color_error')

        # interpolate the color template and the error
        self._template_color_interp = interp1d(self.data['phase'], self.data['color'], kind='cubic', fill_value='extrapolate')
        self._template_error_interp = interp1d(self.data['phase'], self.data['color_error'], kind='cubic', fill_value='extrapolate')

        

    def get_template_color_at_phase(self, template_phases):
        """
        Interpolate the color template and get the color at some phase

        Args:
            phase (list[float]): The phase at which to retrieve the color.
                must be relative to the peak of the reference band self.reference_band

        Returns:
            pd.Series: The color data at the specified phase.
        """

        # only take phases within the template range

        color_interp = self._template_color_interp(template_phases)
        error_interp = self._template_error_interp(template_phases)

        return color_interp, error_interp

    def crop_colors(self, phase, observed_color, corrected_color):
        """
        Crop the corrected color to the template range

        Args:
            phase (list[float]): The phase at which to retrieve the color.
                must be relative to the peak of the reference band self.reference_band
            corrected_color (list[float]): The corrected color at the specified phases.

        Returns:
            pd.Series: The corrected color data at the specified phase within the template range.
        """

        # only take phases within the template range
        mask = (phase >= min(self.data['phase'])) & (phase <= max(self.data['phase']))
        return phase[mask], observed_color[mask], corrected_color[mask]
    

def get_template_file(color_name, sn_type='ic'):

    TEMPLATE_DIR = '/Users/Haille/research/sne_individual/SESN_extinction/CSP_SESNe_color_templates'

    band1, band2 = color_name[0], color_name[-1]  # e.g., 'g' and 'r' from 'g-r'
    # determine which folder 
    # there are 4 folders: BmX, GmX, RmX, VmX
    if band1 in ['B', 'g', 'r', 'V']:
        template_folder = f'{band1.upper()}mX_color_templates'
    elif band2 in ['B', 'g', 'r', 'V']:
        template_folder = f'{band2.upper()}mX_color_templates'
    else:
        raise ValueError(f'Color {color_name} does not match expected bands for template folders.')


    return f'{TEMPLATE_DIR}/{template_folder}/{band1.lower()}m{band2.lower()}_template_{sn_type}_kcorr.mat.txt'



def get_templates(color_names):
    """
    Get color templates for a list of color names.

    Args:
        color_names (list[str]): List of color names (e.g., 'g-r', 'B-V').

    Returns:
        list[ColorTemplate]: List of color templates.
    """

    color_templates = {}
    for color_name in color_names:

        #band1, band2 = color_name[0], color_name[-1]  # e.g., 'g' and 'r' from 'g-r'
        template_file = get_template_file(color_name)

        template_folder = template_file.split('/')[-2]  # e.g., 'GmX_color_templates'
        filename = template_file.split('/')[-1]  # e.g., 'gmr_template_Ic_kcorr.mat.txt'
        
        # Read and create template object
            # the folder name indicates the reference band
            # get the right capitalization for the reference band
        ref_band = template_folder[0]
        ref_band = next((b for b in reference_order if b.lower() == ref_band.lower()), ref_band.upper())
        columns = [f't{ref_band}', 'color', 'uncertainty']

        template_data = ascii.read(template_file, delimiter=' ', names=columns)
        color_templates[color_name] = ColorTemplate(template_data, color_name=color_name)
        print(f'Loaded template: {color_name} from {filename}')

    print(f'\nTotal templates loaded: {len(color_templates)}')
    print(f'Available colors: {list(color_templates.keys())}')

    return color_templates