import pandas as pd
import numpy as np


def calc_class_averages(data, labels, labels_col, average_by_site = False):
    """
    Calculate class averages for the unique labels in the dataset.
    
    Raises:
        ValueError: If the number of rows in data and labels do not match.
    """
    
    if data.shape[0] != labels.shape[0]:
        raise ValueError("The number of rows in data and labels must match.")
    
    if average_by_site is True:
        select_labels = pd.DataFrame(labels.apply(lambda x: f"{x[labels_col]}-{x['site']}", axis=1))
        select_labels.columns = ["class-site"]
        combined = pd.concat([select_labels, data], axis=1)
        reduced = pd.pivot_table(combined,
                                index = ["class-site"],
                                values = combined.columns[1:],
                                aggfunc = 'mean',
                                )
    else:
        select_labels = labels[labels_col]
        combined = pd.concat([select_labels, data], axis=1)
        reduced = pd.pivot_table(combined,
                                index = labels_col,
                                values = combined.columns[1:],
                                aggfunc = 'mean',
                                )
    return reduced

def sort_classes(spectra, labels, labels_col = "Class", sort_order = None): 
    """
    Sort the classes into a specified order, or use the default if none provided.
    
    Args: 
        spectra (pd.Dataframe) : Reflectance data to be sorted
        labels (pd.DataFrame): labels to be sorted
        lables_col (str): Name of the column of labelling to be used to sort
        sort_order (list, optional): List of classes in the desired order
        
    Returns:
        pd.DataFrame: Sorted spectra
        pd.DataFrame: Sorted labels
    
    Raises:
        ValueError: If the number of rows in spectra and labels do not match.
    """
    
    if spectra.shape[0] != labels.shape[0]:
        raise ValueError("The number of rows in spectra and labels must match.")
    
    default_order = ['undaria',
                     'macrocystis',
                     'ecklonia',
                     'durvillaea',
                     'phyllospora',
                     'cystophora',
                     'carpophyllum',
                     'scytosiphon',
                     'petalonia',
                     'acrocarpia',
                     'hormosira',
                     'sargassum',
                     'frondose_rhodophyte',
                     'filamentous_rhodophyte',
                     'ulva',
                     'grass',
                     'mussels',
                     'worm_castings',
                     'barnacle_shells',
                     'shell_litter',
                     'sand',
                     'gravel',
                     'rock']
    if not sort_order:
        sort_order = default_order
    
    wavelengths = spectra.columns
    label_groups = labels.columns
    
    data = pd.concat([labels, spectra], axis = 1)
    data["sort_column"] = data[labels_col]
    data["sort_column"] = pd.Categorical(data["sort_column"], categories=sort_order, ordered=True)
    data = data.sort_values("sort_column")
    labels = data[label_groups] #select_dtypes(include="object")
    spectra = data[wavelengths] #.select_dtypes(include="number")
    return spectra, labels

def make_compound_labels(labels, columns):
    """
    Make compound labels from two existing columns.
    """
    compound_labels = labels.apply(lambda x: f"{x[columns[0]]}-{x[columns[1]]}", axis=1)
    return compound_labels

def scale_down_overexposed_spectra(data, labels, label_col = "Class", plot = True, ref_class = "durvillaea"):

    """
    Scale down the reflectance values for spectra that were previously overexposed (i.e. reflectance values above 1) by matching each over exposed spectrum with a spectrum from that same class in the proper value range.
    Where all spectra of a class are overexposed, the reference spectrum will be drawn from 'durvillaea' (or another defined reference class) as this is the most spectrally diverse class.
    
    Args
    data (pd.DataFrame): DataFrame containing the spectral data, with spectra as rows and wavelengths as columns.
    labels (pd.DataFrame): DataFrame containing the labels for each spectrum.
    label_col (str) : Name of the label column to use, defaults to "Class". 
    ref_class = str: The class to use as a reference for scaling when all spectra of a class are overexposed. Default is "durvillaea".
    
    Outputs    Adjusted DataFrame with overexposed spectra scaled down to match the maximum reflectance values of good spectra from the same class, or from the reference class if all spectra of that class are overexposed.
    
    """
    from random import sample
    import matplotlib.pyplot as plt
    
    over = data.loc[(data.max(axis = 1) >1), :]
    over_labels = labels.loc[over.index]
    good = data.loc[(data.max(axis = 1) <1), :]
    good_labels = labels.loc[good.index]
    
    for class_ in over_labels[label_col].unique():
        if class_ not in good_labels[label_col].unique():
            print(f"All spectra of class {class_} are overexposed. Using {ref_class} as reference for scaling.")
            over_labels.loc[over_labels[label_col] == class_, label_col] = ref_class

    adjusted = data.copy()
    for spectrum in over.index:
        over_class = over_labels.loc[spectrum, label_col]
        good_example = sample(good[good_labels[label_col] == over_class].index.tolist(), k = 1)
        proper_max = good.loc[good_example, :].max(axis = 1).values[0]
        adjusted.loc[spectrum, :] = over.loc[spectrum, :]/over.loc[spectrum, :].max()*proper_max
    
    if plot: 
        plt.plot(over.T)
        plt.title("Original overexposed spectra")
        plt.show()
        
        plt.plot(adjusted.loc[over.index, :].T)
        plt.title("Adjusted overexposed spectra")
        plt.show()
    
    return adjusted

def interpolate_nans_1d(arr):
    """Interpolates and extrapolates nan values.

    Interpolation is linear, compare np.interp(..).
    Adapted from Markus Dutschke 
    (https://stackoverflow.com/a/66570010/28468112)

    Parameters
    ----------
    arr : np.ndarray, shape (N,)
        Array to replace nans in.

    Returns
    -------
    arr_ip : np.ndarray, shape (N,)
        Interpolated array

    """
    assert arr.ndim == 1
    arr_ip = arr.copy()
    arr_ip = pd.to_numeric(arr_ip, errors = 'coerce')

    # interpolation
    inds = np.arange(len(arr_ip))
    nan_msk = pd.isna(arr_ip)
    arr_ip[nan_msk] = np.interp(inds[nan_msk], inds[~nan_msk], arr_ip[~nan_msk])

    return arr_ip