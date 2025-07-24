import os
import uproot # for reading .root files
import time # to measure time to analyse
import math # for mathematical functions such as square root
import awkward as ak # for handling complex and nested data structures efficiently
import numpy as np # # for numerical calculations such as histogramming
import matplotlib.pyplot as plt # for plotting
from matplotlib.ticker import MaxNLocator,AutoMinorLocator # for minor ticks
from lmfit.models import PolynomialModel, GaussianModel # for the signal and background fits
import vector #to use vectors
import requests # for HTTP access
import aiohttp # HTTP client support

"""## Example 1: Reading data

We will use the [atlasopenmagic](https://opendata.atlas.cern/docs/data/atlasopenmagic) to access the open data directly from the ATLAS OpenData Portal so no need to download any samples. First we import the module and load the Open Data release.
"""

import atlasopenmagic as atom
atom.available_releases()
atom.set_release('2025e-13tev-beta')

"""We would like to load the Open Data ntuples which already have been selected (skimmed) to contain at least two photons."""

# Select the skim to use for the analysis
skim = "GamGam"

# Get the files locally, rather than streaming the data (easier on the upstream servers)
local_files = True

"""The data is organized by the collection periods throughout the year. In this notebook, we will use the 2015 data from periods D, E, F, G, H, and J, as well as the 2016 data from periods A, B, C, D, E, F, G, K, and L."""

samples_list = atom.build_data_dataset(skim, protocol='https')

"""Let's try accessing `data15_periodD` in the ATLAS Open Data directory as an example."""

# We shall use the first entry in 'list', 'data15_periodD'
value = samples_list['Data']['list'][0]
print(f"{value = }")

# This is now appended to our file path to retrieve the data_A.4lep.root file
data15_periodD = value #path + "Data/" + value + ".root"

"""Next, let's open the `data15_periodD` file to examine its contents. The file, known as a `tree`, contains multiple entries, each representing an event. For each event, a dictionary stores all relevant information with keys, such as the event number (`eventNumber`), the photon transverse momentum (`photon_pt`), and more.

Details on the variables in the dictionary can be viewed [here](https://cds.cern.ch/record/2707171/files/ANA-OTRC-2019-01-PUB-updated.pdf) in Appendix A.

More information on trees can be viewed [here](https://uproot.readthedocs.io/en/latest/uproot.behaviors.TTree.TTree.html) and [here](https://hsf-training.github.io/hsf-training-uproot-webpage/03-trees/index.html).
"""
print("Data directory?")
subdirectory = input()
print("Accessing" + subdirectory)

# Accessing the file from the online database (":analysis" opens the tree in a desired manner)
if local_files:
    
    local_filename = data15_periodD.split("/")[-1]
    print(f"ACCESSING SAMPLE: {data15_periodD} to {local_filename} ...")
    file_path = os.path.join(subdirectory, local_filename)
    tree = uproot.open(file_path)# + ":analysis")
else: # Stream files
    tree = uproot.open(data15_periodD + ":analysis")
# The number of entries in the tree can be viewed

# All the information stored in the tree can be viewed using the .keys() method.
print("The information stored in the tree is:", tree['analysis;1'].keys())