# -*- coding: utf-8 -*-
"""HyyAnalysis.ipynb



# Commented out IPython magic to ensure Python compatibility.
#install required packages



"""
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
value = samples_list['Data']['list'][2]
print(f"{value = }")

# This is now appended to our file path to retrieve the data_A.4lep.root file
data15_periodD = value #path + "Data/" + value + ".root"

"""Next, let's open the `data15_periodD` file to examine its contents. The file, known as a `tree`, contains multiple entries, each representing an event. For each event, a dictionary stores all relevant information with keys, such as the event number (`eventNumber`), the photon transverse momentum (`photon_pt`), and more.

Details on the variables in the dictionary can be viewed [here](https://cds.cern.ch/record/2707171/files/ANA-OTRC-2019-01-PUB-updated.pdf) in Appendix A.

More information on trees can be viewed [here](https://uproot.readthedocs.io/en/latest/uproot.behaviors.TTree.TTree.html) and [here](https://hsf-training.github.io/hsf-training-uproot-webpage/03-trees/index.html).
"""
print("Data directory?")
subdirectory = 'data15and16'
print("Accessing" + subdirectory)

# Accessing the file from the online database (":analysis" opens the tree in a desired manner)
if local_files:
    local_filename = data15_periodD.split("/")[-1]
    print(f"ACCESSING SAMPLE: {data15_periodD} to {local_filename} ...")
    file_path = os.path.join(subdirectory, local_filename)
    tree = uproot.open(file_path + ":analysis")
else: # Stream files
    tree = uproot.open(data15_periodD + ":analysis")
# The number of entries in the tree can be viewed
print("The number of entries in the tree are:", tree.num_entries)

# All the information stored in the tree can be viewed using the .keys() method.
print("The information stored in the tree is:", tree.keys())

"""Perhaps we'd like to see the energies of the photons.
We can access this from our tree using the key `photon_e`.
"""

tree["photon_e"].arrays()

"""Depending on the analysis, some variables are more revelant than others, providing directly or indirectly better discrimination of the signal with respect to the backgrounds than others.
The most important variables for the $H \rightarrow \gamma\gamma$ analysis can be stored in a list and retrieved later from the tree, and correspond to the following:
"""

variables = ["photon_pt","photon_eta","photon_phi","photon_e",
                            "photon_isTightID","photon_ptcone20"]

"""Now that we understand how to access the information in the `data15_periodD` tree, we can begin our analysis. As mentioned in the introduction, there are two key steps to complete for each event entry:
1. **Cuts** - we need to account for photons selection rules in the event.
Based on the [Higgs boson discovery paper](https://www.sciencedirect.com/science/article/pii/S037026931200857X) and the [Higgs boson decay to photons measurement paper](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.98.052005), one can define some main selection criteria:
- Photon candidates are required to pass identification criteria because there is a risk of misidentifying jets and other particles that can mimic photon signals as actual photons.
- The leading (sub-leading) photon candidate is required to have $E_t$ (transverse energy) > 50 GeV (30 GeV) because background processes frequently generate photons with lower $E_t$. By setting these constraints, we can reduce the impact of background processes and thereby improve the signal-to-background ratio. Given that photons are massless particles, enforcing these requirements on transverse energy is effectively equivalent to enforcing them on transverse momentum.
- Photon candidates are required to have a calorimeter isolation, consisting on the sum of the transverse energies of energy clusters in the calorimeter around a spatial cone centered around the photon, in order to make sure the photons detected are not originating from jets. Additional photon transverse energy relative to the diphoton mass isolation is also required.
- Since the transition between the the barrel and end-cap of the calorimeter can introduce uncertainties in the energy measurements of particles this issue is resolved by excluding the calorimeter barrel/end-cap transition region 1.37 < |η| < 1.52.

We need to filter the data such that in each event, the criteria mentioned above are satisfied.

2. **Mass calculation** - the data to be plotted is the di-photon invariant mass, which can be calculated using the equation: $$m_{\gamma\gamma} = \sqrt{E^2_\text{tot}-\mathbf{p}_\text{tot}\cdot\mathbf{p}_\text{tot}}$$
in units where $c=1$.
$E_\text{tot}$ is the total energy and $\mathbf{p}_\text{tot}$ is the total momentum.
This calculation is performed using the vector array method `.M` on the sum of the photon 4-momenta: (`photon_pt`,`photon_eta`,`photon_phi`,`photon_e`).

From this,
    we can see why we chose those six important variables earlier.
Let's try to perform this two-step analysis for one event in `data15_periodD`.
"""

# This selects the first entry of the tree
entry = tree.arrays(library="ak")[:1]

# Cut on the photon reconstruction quality
photon_reconstruction = entry['photon_isTightID']
# isTightID==True means a photon identified as being well reconstructed, only the events which have True for both photons are kept
photon_reconstruction_cut_bool = (photon_reconstruction[:, 0] == False) | (photon_reconstruction[:, 1]==False) # [:, i] selects the i-th lepton in each event
print("The reconstruction quality of the two photons:", photon_reconstruction[:,0], photon_reconstruction[:,1])
print(f"Apply cut based on reconstruction quality requirements?{photon_reconstruction_cut_bool}")

# Cut on the transverse momentum
photon_pt = entry['photon_pt']
# Only the events where the leading photon has transverse momentum (pt) > 50 GeV and the sub-leading photon has pt > 30 GeV are kept
# Since the two photons for each entry are ordered, the first photon is the leading one and the second one is the sub-leading one
photon_pt_cut_bool = (photon_pt[:,0] < 50) | (photon_pt[:,1] < 30)
print("The transverse momentum of the two photons:", photon_pt[:,0], photon_pt[:,1])
print(f"Apply cut based on the transverse momentum requirements?{photon_pt_cut_bool}")

# Cut on the calorimeter isolation
photon_ptcone20 = entry['photon_ptcone20']
# Only the events where the invidivual photon calorimeter isolation is less than 5.5% are kept
photon_caloiso_cut_bool = (((photon_ptcone20[:,0]/photon_pt[:,0]) > 0.055) | ((photon_ptcone20[:,1]/photon_pt[:,1]) > 0.055))
print("The calorimeter isolation of the two photons:", (photon_ptcone20[:,0]/photon_pt[:,0]), (photon_ptcone20[:,1]/photon_pt[:,1]))
print(f"Apply cut based on the calorimeter isolation requirements?{photon_caloiso_cut_bool}")

# Cut on the pseudorapidity in the barrel/end-cap transition region
photon_eta = entry['photon_eta']
# Only the events where modulus of photon_eta is outside the range 1.37 to 1.52 are kept
condition_0 = (np.abs(photon_eta[:, 0]) < 1.52) & (np.abs(photon_eta[:, 0]) > 1.37)
condition_1 = (np.abs(photon_eta[:, 1]) < 1.52) & (np.abs(photon_eta[:, 1]) > 1.37)
photon_eta_cut_bool = (condition_0 | condition_1)
print("The eta of the two photons:", photon_eta[:,0], photon_eta[:,1])
print(f"Apply cut based on the eta requirements?{photon_eta_cut_bool}")

# This calculates the invariant mass of the 2-photon state
p4 = vector.zip({"pt": entry['photon_pt'], "eta": entry['photon_eta'], "phi": entry['photon_phi'], "e": entry['photon_e']})
invariant_mass = (p4[:, 0] + p4[:, 1]).pt # .M calculates the invariant mass



photon_es = float(entry['photon_e'][0][0]), " | ", float(entry['photon_e'][0][1])
photon_etas = entry['photon_eta']
photon_phi = entry['photon_phi']
print("Photon energies:", photon_es)
print("Photon energies:", entry['photon_e'])
print("Photon etas:", photon_etas)
print("Photon phi:", photon_phi)

e_constant = np.exp(1) 

photon_energy1 = entry['photon_e'][0][0]
photon_pt1 = entry['photon_pt'][0][0]
eta1 = float(entry["photon_eta"][0][0])
phi1 = float(entry["photon_phi"][0][0])

photon_theta1 = 2*math.atan(e_constant**(-eta1))
pz1 = math.cos(photon_theta1)*photon_energy1
#px1 = math.cos(phi1)*math.sin(photon_theta1)*photon_energy1
#py1 = math.sin(phi1)*math.sin(photon_theta1)*photon_energy1
px1 = photon_pt1*math.cos(phi1)
py1 = photon_pt1*math.sin(phi1)



photon_energy2 = entry['photon_e'][0][1]
photon_pt2 = entry['photon_pt'][0][1]
eta2 = float(entry["photon_eta"][0][1])
phi2 = float(entry["photon_phi"][0][1])

photon_theta2 = 2*math.atan(e_constant**(-eta2))
pz2 = math.cos(photon_theta2)*photon_energy2
#px2 = math.cos(phi2)*math.sin(photon_theta2)*photon_energy2
#py2 = math.sin(phi2)*math.sin(photon_theta2)*photon_energy2
px2 = photon_pt2*math.cos(phi2)
py2 = photon_pt2*math.sin(phi2)

print("Photon 1: theta = ", photon_theta1, "pz1 = ", pz1, "px1 = ", px1, "py1 = ", py1)
print("Photon 2: theta = ", photon_theta2, "pz2 = ", pz2, "px1 = ", px2, "py1 = ", py2)

invariant_mass_of_system_squared = (photon_energy1 + photon_energy2)**2 - (px1 + px2)**2 - (py1 + py2)**2 - (pz1 + pz2)**2
pt_of_system = (px1 + px2)**2 + (py1 + py2)**2
print("self-calculated invariant mass:",math.sqrt(invariant_mass_of_system_squared))
print("self-calculated pt:",math.sqrt(pt_of_system))

print(f"The invariant mass of the 2-photon state is: {invariant_mass} GeV")



# Cut on the invariant mass based isolation
# Only the events where the invididual photon invariant mass based isolation is larger than 35% are kept
photon_massiso_cut_bool = ((photon_pt[:,0]/invariant_mass) < 0.35) | ((photon_pt[:,1]/invariant_mass) < 0.35)
print("The invariant mass based isolation of the two photons:", (photon_pt[:,0]/invariant_mass), (photon_pt[:,1]/invariant_mass))
print(f"Apply cut based on the invariant mass based isolation requirements?{photon_massiso_cut_bool}")


