# Frozen TMol atom-comparison inputs

The search panel contains 198 structures. The final matched registry has 12,906 directed native-channel contacts in 197 structures and 195 sequence clusters. Counts by class are 201 side-chain hydrogen bonds, 521 salt bridges, 2,805 side-chain/backbone hydrogen bonds, 9,223 nonpolar contacts, 126 T-shaped pi contacts and 30 cation-pi contacts.

Use the native amino-acid channel. The magnitude is the absolute value of the signed contribution summed over the designated partner atom set. The share is 100 times the sum of individual absolute designated-atom contributions divided by the sum of individual absolute contributions on the original supported partner-heavy-atom mask. Aromatic sets contain the six specified ring carbons. Hydrogens belong to their bonded heavy atom for TMol accounting.

Aggregate contacts equally within each structure and class, structures equally within each sequence cluster, and clusters equally. Preserve all registered identities and support masks. The final pi roster excludes 5GJ9:t_pi_pi:A89:A68 and contains 126 T-shaped contacts.

Prepare the same observed coordinates, build missing atoms, optimize hydrogens and score the nine beta2016 nonbonded terms through the frozen implementation. Side-chain and whole-residue target scopes are separate. The atom comparison uses no Cartesian minimization or FastRelax. Figure 2 uses its independently registered local-FastRelax mutation protocol.

The companion JSON retains the full numerical contract. Author-machine locators have English evidence identifiers; original source hashes and localization changes are recorded in the portable manifest and normalization receipt. Source PDB bytes are verified by the structure manifest.
