#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate and grade long-context Needle-in-a-Haystack (NIAH) prompts for ModuQB2.

Uses only the Python standard library and `tools/tokenizer.py`.

Modes:
  --generate  Synthesize diverse, deterministic long-context essay/technical
              haystacks with a unique passkey needle inserted at `--depth`,
              formatted via `BpeDecoder.format_chat(..., thinking=False)`.
  --grade     Decode engine JSONL outputs, check exact needle substring match,
              and print a formatted performance and pass/fail summary table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenizer import BpeDecoder, load_decoder  # noqa: E402

DEFAULT_TOKENIZER = "/home/ttuser/experiments/strata/strata-data/tokenizer-ds41-1214"
DEFAULT_LENGTHS = "32768,65536,131072"
DEFAULT_DEPTH = 0.50
DEFAULT_SEED = 42
MAX_LEN_TOLERANCE = 64

CANONICAL_NEEDLES: dict[int, str] = {
    32768: "QB2-TASQ-32K-8472",
    65536: "QB2-TASQ-64K-5193",
    131072: "QB2-TASQ-128K-9047",
}

PREAMBLE = (
    "Below is a collection of technical essays, engineering monographs, and field "
    "notes drawn from multiple disciplines. Read the full text carefully and "
    "answer the question at the end."
)

QUESTION = (
    "What is the exact secret QuietBox verification code mentioned in the "
    "document above? Reply with ONLY the code."
)

# 48 distinct technical, scientific, and historical topics (5 sentences each = 240 sentences).
# Avoids angle brackets and any passkey/code distractors.
BASE_TOPICS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Memory Hierarchy Engineering",
        (
            "Modern processors bridge the latency gap between arithmetic pipelines and external dynamic memory through multi-level inclusive and non-inclusive cache hierarchies.",
            "Hardware prefetchers monitor stride patterns across physical pages, yet irregular pointer chasing still stalls reorder buffers whenever miss status holding registers saturate.",
            "Cache line alignment along sixty-four-byte boundaries prevents split-line transactions that otherwise double tag lookups and consume extra store-buffer capacity.",
            "Software tiling decomposes large matrix operands into working blocks sized strictly below the private level-two cache footprint to preserve temporal locality.",
            "When multiple cores share a last-level slice over a mesh interconnect, directory snooping traffic often dominates effective latency more than raw dram row activation.",
        ),
    ),
    (
        "DRAM Bank Architecture",
        (
            "Synchronous dynamic memory arrays organize bit cells into independent bank groups so controllers can interleave row activations while hiding precharge penalties.",
            "Frequent bank conflicts force repeated closing and reopening of sense amplifiers, slashing sustained throughput to a small fraction of peak bus bandwidth.",
            "Periodic refresh commands temporarily block normal read and write scheduling, creating measurable tail-latency spikes in real-time streaming pipelines.",
            "Memory controllers deploy open-page scheduling policies for sequential scans while shifting toward closed-page heuristics under randomized transactional workloads.",
            "Thermal drift accelerates capacitor charge leakage inside dense cell arrays, prompting controllers to tighten refresh intervals at elevated junction temperatures.",
        ),
    ),
    (
        "Interconnect Topologies",
        (
            "Two-dimensional torus networks eliminate perimeter bottlenecks found in open meshes by wrapping boundary links across opposite edges of the silicon die.",
            "Wormhole routing reduces buffer requirements inside each switch hop by forwarding flits before the tail of a packet even enters the local router.",
            "Virtual channels decouple logical traffic classes over shared physical wires, preventing head-of-line blocking and breaking cyclic credit deadlocks.",
            "Collective reductions over ring topologies achieve near-optimal link utilization for large tensors, though startup latency grows linearly with participant count.",
            "Adaptive routing algorithms inspect downstream credit occupancy before steering bursts around transient hot spots caused by uneven all-to-all exchanges.",
        ),
    ),
    (
        "SIMD Vector Pipelines",
        (
            "Wide vector registers amortize instruction fetch and decode energy across dozens of parallel arithmetic lanes operating in lockstep on contiguous memory.",
            "Predicated mask registers let compilers flatten short conditional branches into branchless select operations without incurring pipeline flush penalties.",
            "Gather and scatter instructions support indirect indexing across sparse structures, although uncoalesced cache misses sharply limit their speedup over scalar loops.",
            "Sustained throughput depends heavily on balancing fused multiply-add latency against independent accumulator chains so execution ports remain fully fed.",
            "Unaligned loads crossing cache-line or page boundaries occasionally trigger microarchitectural replays that disrupt otherwise smooth loop unrolling schedules.",
        ),
    ),
    (
        "RISC-V Microarchitecture",
        (
            "Modular instruction set extensions allow silicon architects to compose lean microcontroller cores or wide out-of-order application processors from one shared base.",
            "Vector-length agnostic programming lets compiled binaries scale seamlessly across implementations offering different hardware register widths without recompilation.",
            "Compressed sixteen-bit encodings shrink instruction cache footprints substantially, lowering front-end miss rates across branch-heavy control firmware.",
            "Hardware performance counters track retired instructions, branch mispredictions, and stalled dispatch cycles to guide profile-driven layout optimizations.",
            "Privileged mode separation enforces strict memory isolation between bare-metal firmware supervisors and user-level compute kernels sharing a single die.",
        ),
    ),
    (
        "PCIe Direct Memory Access",
        (
            "Scatter-gather descriptor rings allow peripheral engines to stream bulk buffers straight across host memory without waking the host processor on every block.",
            "Write-combining memory mappings coalesce contiguous bursts into full bus payloads, avoiding partial-transaction overhead on programmed input-output registers.",
            "Completion reordering rules permit posted writes to overtake non-posted reads unless explicit fence barriers enforce strict device-side visibility.",
            "Interrupt moderation timers batch completion notifications during sustained bursts so kernel handlers do not thrash cache lines under high packet rates.",
            "NUMA-aware buffer allocation pins host staging rings onto memory channels physically adjacent to the root complex attached to the accelerator slot.",
        ),
    ),
    (
        "Consensus Protocols",
        (
            "Replicated state machines guarantee linearizable reads and writes by electing a single leader responsible for ordering log entries across a fault-tolerant quorum.",
            "Randomized election timeouts break symmetry when network partitions split votes, letting a healthy majority converge rapidly once connectivity returns.",
            "Log compaction replaces long prefixes of applied mutations with durable snapshots so restarted replicas can catch up without replaying months of history.",
            "Read leases allow leaders to serve consistent queries locally without a full quorum round-trip provided hardware clocks stay within bounded drift margins.",
            "Pre-vote phases stop isolated nodes with stale terms from disrupting stable leaders when transient cable drops reconnect to the cluster.",
        ),
    ),
    (
        "Log-Structured Merge Trees",
        (
            "Write-optimized storage engines buffer incoming mutations in sorted memory tables and flush sequential runs to disk to eliminate random write amplification.",
            "Background compaction merges overlapping sorted files across levels, reclaiming deleted tombstones while bounding the number of runs queried during point lookups.",
            "Per-file Bloom filters reside in memory to reject absent keys in constant time, sparing solid-state drives from unnecessary page reads.",
            "Leveled compaction favors predictable read amplification and tight space overhead, whereas tiered compaction prioritizes raw ingest bandwidth under heavy bursts.",
            "Rate limiters throttle background merge streams so compaction traffic does not starve foreground client queries of input-output queue depth.",
        ),
    ),
    (
        "Tail Latency Mitigation",
        (
            "In large fan-out services, even a one-percent slow-response rate on individual shards causes the aggregate request to suffer delays almost half the time.",
            "Hedged requests issue a secondary lookup to a backup replica whenever the primary call crosses a tight latency percentile threshold, canceling whichever loses.",
            "Queueing jitter often stems from garbage collection pauses, background log rotation, or power-management frequency transitions rather than median compute cost.",
            "Admission control sheds excess load early at the ingress proxy so backend workers operate below saturation instead of accumulating unbounded wait queues.",
            "High-resolution histograms preserve percentile fidelity across distributed traces where simple arithmetic averages obscure severe upper-tail outliers.",
        ),
    ),
    (
        "Congestion Control",
        (
            "Loss-based transport algorithms expand their sending window until router buffers overflow, unintentionally inducing standing queues known as bufferbloat.",
            "Explicit congestion notification marks packet headers before drops occur, allowing endpoints to back off smoothly without triggering retransmission timeouts.",
            "Model-based rate controllers periodically probe bottleneck bandwidth and minimum propagation delay to keep flight sizes near the bandwidth-delay product.",
            "Pacing spreads packet transmissions evenly across each round-trip interval rather than dumping microbursts that overwhelm shallow datacenter switch buffers.",
            "Fairness across competing flows becomes challenging when short interactive messages share congested links with long-lived bulk replication streams.",
        ),
    ),
    (
        "Deterministic Simulation Testing",
        (
            "Replacing real sockets, clocks, and thread schedulers with a seeded discrete-event simulator lets engineers reproduce rare distributed bugs deterministically.",
            "Injecting synthetic packet drops, asymmetric partitions, and abrupt process crashes uncovers subtle state-machine violations long before production deployment.",
            "Because simulated time advances immediately when all tasks block on timers, a single workstation can test years of cluster uptime within minutes.",
            "Linearizability checkers inspect recorded operation histories against sequential specifications to detect stale reads or lost commits automatically.",
            "Shrinking harnesses minimize failing fault schedules down to the shortest sequence of network events required to trigger an invariant failure.",
        ),
    ),
    (
        "Compiler Register Allocation",
        (
            "Graph-coloring allocators model live variable interference as vertices and edges, assigning physical registers whenever the local chromatic number permits.",
            "Linear-scan allocation trades a modest loss in register packing efficiency for fast compile times suited to just-in-time execution environments.",
            "Rematerializing cheap constants or address offsets often beats spilling values to the stack frame when register pressure peaks inside inner loops.",
            "Live-range splitting breaks long intervals around cold branches so hot loop bodies retain scarce registers without unnecessary callee-save traffic.",
            "Coalescing eliminates redundant move instructions across basic block boundaries whenever source and destination ranges do not simultaneously overlap.",
        ),
    ),
    (
        "Polyhedral Loop Optimization",
        (
            "Affine loop nests represent iteration spaces as integer polyhedra, enabling compilers to check data dependence legality before reordering execution schedules.",
            "Loop interchange aligns inner traversals with row-major memory layouts so hardware prefetch streams stay sequential instead of striding across pages.",
            "Skewing and tiling expose wavefront parallelism across stencil computations where each grid point depends on previously updated spatial neighbors.",
            "Loop fusion merges adjacent traversals over the same array so intermediate results stay hot in registers rather than streaming out to external memory.",
            "Code generation reconstructs clean loop bounds from transformed polyhedra while minimizing guard branches inside the steady-state inner kernel.",
        ),
    ),
    (
        "Garbage Collection Design",
        (
            "Generational collectors exploit the empirical observation that most heap objects die young, scanning small nursery regions frequently while deferring full sweeps.",
            "Concurrent marking traces reachable pointer graphs alongside mutator threads using write barriers to capture newly installed references safely.",
            "Compacting collectors slide surviving allocations together to eliminate external fragmentation and restore fast bump-pointer allocation in free space.",
            "Region-based collectors partition the heap into uniform fixed-size blocks so reclamation prioritizes areas with the highest ratio of dead bytes.",
            "Escape analysis inside optimizing compilers proves when temporary structures never leave a stack frame, avoiding heap allocation overhead entirely.",
        ),
    ),
    (
        "Formal Verification Methods",
        (
            "Model checkers exhaustively explore finite state graphs of concurrent protocols to verify safety invariants and freedom from livelock.",
            "Satisfiability modulo theories solvers discharge intricate arithmetic and bit-vector proof obligations arising from low-level hardware pipeline specifications.",
            "Inductive invariants summarize reachable system states so theorem provers can establish correctness across arbitrarily large inputs and unbounded execution traces.",
            "Separation logic reasons modularly about mutable pointer structures by asserting that distinct heap regions remain disjoint during local updates.",
            "Refinement proofs link abstract high-level specifications to optimized machine implementations, guaranteeing that every concrete trace matches an allowed behavior.",
        ),
    ),
    (
        "Numerical Stability in Reduced Precision",
        (
            "Narrow floating-point formats conserve memory bandwidth and register area, yet reduced mantissa width amplifies catastrophic cancellation during subtraction.",
            "Block-scaled formats attach a shared exponent to small groups of values, preserving local dynamic range without paying full floating-point overhead per scalar.",
            "Accumulating partial dot products in wide precision before down-casting final results prevents progressive drift across long reduction dimensions.",
            "Stochastic rounding introduces unbiased noise at the least significant bit, allowing small incremental updates to register instead of vanishing to zero.",
            "Outlier channels with unusually large activation magnitudes distort uniform quantizers unless per-channel scaling or orthogonal rotations redistribute variance.",
        ),
    ),
    (
        "Quantization Error Analysis",
        (
            "Scalar uniform quantizers partition a bounded interval into equal steps whose mean squared distortion scales inversely with the square of the level count.",
            "Vector quantization maps multi-dimensional blocks jointly onto learned centroids, capturing correlation structure across coordinates that scalar schemes miss.",
            "Lloyd-Max iteration alternates between nearest-centroid assignment and cluster-mean updates to minimize empirical reconstruction error on calibration datasets.",
            "Asymmetric range mapping aligns minimum and maximum endpoints independently, preventing wasted quantization bins on skewed non-negative activation distributions.",
            "Sensitivity profiling reveals that early embedding projections and final output layers typically tolerate less compression than middle feed-forward blocks.",
        ),
    ),
    (
        "Paged Attention Memory Management",
        (
            "Dynamic sequence lengths cause contiguous key-value buffers to suffer severe internal fragmentation whenever conservative maximum capacities are pre-allocated.",
            "Virtual block tables map logical sequence positions onto fixed-size physical memory pages, allowing concurrent requests to grow incrementally on demand.",
            "Prefix sharing aliases identical prompt blocks across multiple active sequences with copy-on-write semantics whenever generations diverge.",
            "Coalesced page reads fetch contiguous chunks of cached keys and values along the head dimension to keep memory controllers near peak efficiency.",
            "Eviction policies swap cold conversation pages to slower host memory tiers while keeping active decode slots pinned inside high-bandwidth device memory.",
        ),
    ),
    (
        "Speculative Decoding Mechanics",
        (
            "Autoregressive generation is usually memory-bandwidth bound during single-token decoding because full model weights must be read for one vector multiply.",
            "A lightweight draft mechanism proposes several candidate continuation tokens that the target model evaluates together in a single parallel verification step.",
            "Rejection sampling adjusts acceptance probabilities using exact likelihood ratios so the resulting output distribution matches the target model without bias.",
            "Tree-structured candidate drafts evaluate multiple branching continuations simultaneously, raising expected accepted tokens per step when uncertainty grows.",
            "Draft overhead must remain small relative to target latency, otherwise proposing too many speculative steps yields diminishing net speedups.",
        ),
    ),
    (
        "Sparse Mixture Routing",
        (
            "Conditional computation scales total parameter capacity dramatically while keeping per-token floating-point operations bounded by activating only a few experts.",
            "Gating networks score candidate experts from the incoming hidden state and dispatch tokens along top-scoring pathways weighted by normalized probabilities.",
            "Load-balancing auxiliary losses discourage routing collapse in which a handful of popular experts receive most traffic while others remain undertrained.",
            "During batched execution, dynamic token routing creates uneven expert workloads that require careful permutation and padded group scheduling.",
            "Shared dense experts capture common linguistic patterns across all inputs, freeing routed specialists to focus on domain-specific features.",
        ),
    ),
    (
        "Spectral Graph Theory",
        (
            "The eigenvalues of the normalized graph Laplacian encode global connectivity, bottleneck conductance, and natural community structure across complex networks.",
            "Cheeger's inequality bounds the minimum edge cut of a graph directly in terms of its second smallest Laplacian eigenvalue, known as algebraic connectivity.",
            "Spectral clustering embeds vertices using leading eigenvectors before applying geometric partitioning, uncovering non-convex clusters missed by raw distance metrics.",
            "Random walks on expander graphs mix toward their stationary distribution in logarithmic steps because their spectral gap stays bounded away from zero.",
            "Graph signal processing generalizes classical Fourier analysis to irregular domains by decomposing node attributes along orthogonal Laplacian eigenbases.",
        ),
    ),
    (
        "Information Theory Foundations",
        (
            "Shannon entropy quantifies the fundamental lower bound on average bit length needed to encode symbols drawn from a stationary memoryless source.",
            "Relative entropy measures the excess coding cost incurred when an encoder designs its prefix table for an approximate distribution instead of the true source.",
            "Arithmetic coding approaches the theoretical entropy limit closely by mapping entire symbol streams onto narrowing subintervals of the unit line.",
            "Channel capacity establishes the maximum reliable transmission rate achievable over noisy links when block lengths grow sufficiently large.",
            "Rate-distortion theory characterizes the optimal frontier trading compressed bit rate against tolerable mean reconstruction error for continuous sources.",
        ),
    ),
    (
        "Queueing Theory in Systems",
        (
            "Little's law links average concurrency, arrival rate, and mean sojourn time across any stable work-conserving system regardless of arrival distribution.",
            "Waiting times escalate nonlinearly as utilization approaches unity, explaining why healthy latency-sensitive services maintain deliberate headroom.",
            "Pooling multiple identical servers behind a single shared queue reduces expected delay compared with partitioning incoming arrivals statically across separate queues.",
            "Heavy-tailed service time distributions cause first-come first-served queues to suffer severe head-of-line delays unless shortest-remaining-time scheduling intervenes.",
            "Priority scheduling protects short control messages from bulk background transfers while requiring aging rules to prevent indefinite starvation of lower classes.",
        ),
    ),
    (
        "Numerical Linear Algebra",
        (
            "Householder reflections construct orthogonal triangular factorizations with backward stability even when columns of the input matrix are nearly collinear.",
            "Iterative Krylov subspace solvers approximate solutions to massive sparse linear systems using only matrix-vector products without materializing dense inverses.",
            "Preconditioners transform ill-conditioned operators into well-clustered spectra so conjugate gradient iterations converge in a small fraction of original steps.",
            "Singular value decomposition isolates principal energy directions, supporting low-rank approximation and noise filtering across high-dimensional measurement tables.",
            "Blocked panel factorizations shift most arithmetic work from memory-bound vector updates into compute-bound matrix multiplications.",
        ),
    ),
    (
        "Error-Correcting Algorithms",
        (
            "Low-density parity-check designs use sparse bipartite Tanner graphs so iterative belief propagation approaches channel capacity at practical hardware complexity.",
            "Reed-Solomon algebraic schemes correct burst symbol erasures effectively, making them staples of archival storage arrays and deep-space telemetry links.",
            "Soft-decision decoding preserves continuous log-likelihood ratios from analog demodulators instead of discarding confidence information through hard bit slicing.",
            "Concatenated architectures pair an inner convolutional decoder with an outer algebraic block checker to suppress residual error floors cleanly.",
            "Syndrome extraction allows hardware memory scrubbers to detect and repair single-bit flips silently before cosmic radiation accumulates uncorrectable double errors.",
        ),
    ),
    (
        "Stochastic Calculus Applications",
        (
            "Brownian motion paths are continuous almost everywhere yet nowhere differentiable, requiring quadratic variation terms whenever applying chain-rule expansions.",
            "Mean-reverting Ornstein-Uhlenbeck processes model noisy physical systems pulled steadily back toward an equilibrium baseline by linear restoring forces.",
            "Monte Carlo path estimators converge at an inverse square-root rate in sample count, motivating variance reduction via antithetic pairs and control variates.",
            "Martingale decompositions separate predictable drift trends from zero-mean innovation noise across sequential time-series observations.",
            "Discretizing stochastic differential equations carefully avoids numerical blow-up when stiff drift coefficients interact with state-dependent diffusion amplitudes.",
        ),
    ),
    (
        "Maritime Chronometry History",
        (
            "Before reliable marine timekeepers existed, navigators could estimate latitude from solar altitude yet struggled for centuries to fix longitude at open sea.",
            "Temperature-compensated bimetallic balance wheels counteracted the stiffening and softening of hairsprings as vessels sailed from cold northern ports into tropical latitudes.",
            "Detent escapements reduced sliding friction inside shipboard clocks, freeing the balance wheel to oscillate almost undisturbed except during brief impulse contacts.",
            "Captains routinely carried three independent chronometers so mutual comparison could expose a drifting mechanism before dead-reckoning errors compounded near reefs.",
            "Standardized time-ball drops atop coastal observatories allowed departing crews to record exact daily drift rates while anchored in calm harbor waters.",
        ),
    ),
    (
        "Typography and Movable Type",
        (
            "Punchcutters sculpted hardened steel letterforms by hand at actual reading size, balancing subtle optical weight differences between bowls, stems, and hairlines.",
            "Adjustable hand molds let early workshops cast thousands of uniform lead-antimony sorts with identical body height while accommodating varying letter widths.",
            "Optical sizing widens counter spaces and strengthens delicate serifs in small footnote faces so ink spread on damp rag paper never clogs letter interiors.",
            "Micro-typographic margin protrusion shifts punctuation slightly past the vertical column edge to make justified blocks appear visually straighter to readers.",
            "Modern hinting algorithms snap curve outlines onto coarse pixel grids so diagonal strokes retain consistent contrast across low-density displays.",
        ),
    ),
    (
        "Deep-Sea Hydrothermal Ecology",
        (
            "Along mid-ocean spreading ridges, cold seawater percolates through fractured basalt crust, reacts with hot magma chambers, and erupts back as mineral-rich plumes.",
            "Chemosynthetic bacteria oxidize dissolved hydrogen sulfide and methane to fix organic carbon in total darkness without relying on solar photosynthesis.",
            "Giant tube worms lack digestive tracts entirely, housing dense colonies of symbiotic microbes inside specialized vascular organs nourished by hemoglobin-rich blood.",
            "Precipitating iron and copper sulfides build towering porous chimneys that collapse and regenerate repeatedly as subsurface plumbing shifts.",
            "Isolated vent fields act like ecological islands whose endemic fauna disperse across abyssal plains via buoyant larval stages carried by deep boundary currents.",
        ),
    ),
    (
        "Urban Rail Scheduling",
        (
            "High-frequency metro corridors suffer from bus-bunching instabilities whenever a slight boarding delay lengthens the headway ahead and packs more riders onto the trailing train.",
            "Moving-block signaling replaces fixed trackside circuits with continuous radio telemetry, letting trains follow safely at dynamic braking distances rather than rigid zones.",
            "Timetable recovery margins insert small dwell buffers at major transfer stations to absorb minor door-holding delays before perturbations ripple across junctions.",
            "Turnback sidings at intermediate termini allow operators to run tighter short-turn loops through dense downtown cores while conserving rolling stock on outer branches.",
            "Regenerative braking feeds kinetic energy from decelerating cars back into the traction catenary whenever an accelerating train nearby draws power simultaneously.",
        ),
    ),
    (
        "Seismic Wave Propagation",
        (
            "Earthquake ruptures radiate compressional primary waves that travel swiftly through solid rock and liquid cores ahead of slower transverse shear waves.",
            "Surface Rayleigh and Love waves attenuate more gradually with epicentral distance than body waves, causing much of the sustained shaking felt in sedimentary basins.",
            "Dense borehole seismometer arrays triangulate hypocenters within seconds, issuing automated warnings to railways and power substations ahead of destructive shear fronts.",
            "Ambient noise tomography cross-correlates continuous oceanic microseisms across pairs of stations to image crustal velocity structure without waiting for large quakes.",
            "Liquefaction occurs when cyclic seismic shaking raises pore-water pressure inside loose saturated sands until grain contacts lose shear strength abruptly.",
        ),
    ),
    (
        "Botanical Taxonomy and Herbaria",
        (
            "Pressed herbarium sheets preserve diagnostic floral structures, stipules, and leaf venation alongside handwritten collection labels recording elevation and habitat.",
            "Binomial nomenclature anchors every recognized species to a designated physical type specimen archived in an indexed museum cabinet for future comparison.",
            "Molecular phylogenetics frequently overturns older morphological groupings when convergent evolution produces similar drought adaptations across unrelated lineages.",
            "Dichotomous identification keys guide field botanists through paired anatomical contrasts, narrowing hundreds of regional candidates to a single taxon.",
            "Digitizing centuries-old voucher collections exposes historical shifts in flowering phenology linked to multi-decade regional temperature trends.",
        ),
    ),
    (
        "Concert Hall Acoustics",
        (
            "Listeners perceive musical warmth and envelopment most strongly when early lateral reflections arrive from side walls within eighty milliseconds of the direct sound.",
            "Shoebox-shaped halls with narrow widths and tall coffered ceilings naturally scatter high frequencies while sustaining rich bass reverberation times around two seconds.",
            "Acoustic diffusers built from quadratic-residue depth sequences break up harsh flutter echoes without absorbing valuable reverberant energy.",
            "Canopy reflectors suspended above orchestral stages return crisp ensemble cues to musicians so string and woodwind sections stay tightly synchronized.",
            "Variable absorptive banners retract into wall pockets during symphonic performances and deploy for amplified speech to improve consonant intelligibility.",
        ),
    ),
    (
        "Cartographic Projections",
        (
            "No planar map can preserve area, angle, distance, and direction simultaneously because a spherical surface possesses nonzero Gaussian curvature everywhere.",
            "Conformal projections maintain local angular fidelity for coastal charts and meteorological wind vectors at the cost of dramatic polar area inflation.",
            "Equal-area projections support accurate thematic comparisons of forest cover and population density while skewing continental silhouettes near outer meridians.",
            "Transverse cylindrical strips center minimal scale distortion along narrow north-south zones, forming the geometric backbone of national topographic grids.",
            "Modern web tiling systems slice global maps into hierarchical quadtrees so map viewers stream only visible zoom patches across changing viewports.",
        ),
    ),
    (
        "Glacial Hydrology",
        (
            "Summer surface meltwater drains downward through vertical moulins into branching subglacial channels carved along the ice-bedrock interface.",
            "Elevated basal water pressure reduces effective normal stress beneath temperate glaciers, lubricating seasonal accelerations in ice-sheet sliding velocity.",
            "Proglacial lakes impound vast melt volumes behind fragile unconsolidated moraine dams whose sudden failure can unleash catastrophic outburst floods downstream.",
            "Ice-penetrating radar profiles map hidden subglacial topography and basal water pockets across kilometers of overlying firn and compacted blue ice.",
            "Mass-balance stake networks compare winter snow accumulation against summer ablation across elevation bands to track long-term watershed storage.",
        ),
    ),
    (
        "Radio Interferometry",
        (
            "Combining phase-coherent signals from widely separated parabolic dishes synthesizes an effective aperture matching the maximum baseline distance between antennas.",
            "Earth rotation sweeps each antenna pair along elliptical tracks in the spatial frequency plane, progressively filling missing Fourier coverage over a multi-hour observation.",
            "Hydrogen maser atomic clocks stamp raw baseband samples with picosecond stability so distant stations can correlate recordings offline without fiber links.",
            "Tropospheric water vapor introduces erratic phase delays at millimeter wavelengths, requiring frequent calibration scans against bright compact quasars.",
            "Deconvolution algorithms iteratively subtract the dirty beam response of sparse antenna layouts to reconstruct crisp celestial intensity maps.",
        ),
    ),
    (
        "Single-Crystal Turbine Alloys",
        (
            "Gas turbine blades spinning inside high-pressure stages endure extreme centrifugal stress and oxidizing exhaust gases exceeding the melting point of bare nickel.",
            "Directional solidification eliminates transverse grain boundaries where high-temperature creep cavitation normally initiates and propagates under sustained load.",
            "Laser-drilled film-cooling passages bleed compressed air through microscopic surface slots, blanketing the airfoil exterior in a protective thermal boundary layer.",
            "Ceramic thermal-barrier coatings bonded over metallic underlayers drop underlying superalloy metal temperatures by well over a hundred degrees.",
            "Coherent gamma-prime precipitates embedded inside the alloy matrix obstruct dislocation glide, preserving mechanical strength across thousands of thermal cycles.",
        ),
    ),
    (
        "Archival Library Cataloging",
        (
            "Authority control reconciles variant author spellings, pseudonyms, and institutional renamings under stable canonical identifiers across decades of acquisitions.",
            "Controlled subject vocabularies organize multidisciplinary holdings hierarchically so researchers uncover related treatises even when titles use archaic terminology.",
            "Acid-free rag enclosures and cool low-humidity vaults slow cellulose hydrolysis that otherwise turns wood-pulp nineteenth-century periodicals brittle.",
            "Provenance notes document previous owners, marginal annotations, and binding repairs, illuminating how rare manuscripts circulated among historical scholars.",
            "Federated bibliographic protocols let regional universities cross-search millions of catalog holdings without duplicating bulky metadata stores centrally.",
        ),
    ),
    (
        "Suspension Bridge Mechanics",
        (
            "Main parabolic cables carry dead and live deck loads purely in tension, transferring huge horizontal pull forces into massive concrete anchorages embedded in bedrock.",
            "Aerodynamic box-girder decks with streamlined fairings suppress vortex-induced torsional flutter that threatened slender mid-century truss spans in crosswinds.",
            "Spinning individual galvanized steel wires in situ across temporary catwalks builds composite cables far stronger than prefabricated bars of equivalent weight.",
            "Thermal expansion joints and elastomeric bearings accommodate substantial seasonal deck length changes without inducing secondary bending moments in the towers.",
            "Tuned mass dampers housed inside tall bridge pylons counteract narrow-band wind resonance during both erection phases and severe coastal storms.",
        ),
    ),
    (
        "Photolithography Optics",
        (
            "Extreme ultraviolet scanners reflect thirteen-nanometer light off multilayer molybdenum-silicon mirrors inside high-vacuum chambers because ordinary glass absorbs the beam.",
            "Optical proximity correction distorts photomask polygons with sub-resolution assist features so diffracted light prints crisp corners onto photoresist wafers.",
            "Immersion lithography inserts purified water between the final lens element and silicon surface, raising the effective numerical aperture past unity.",
            "Overlay metrology measures alignment shifts down to single nanometers across sequential patterning layers to keep vertical vias centered on metal tracks.",
            "Stochastic photon shot noise causes slight line-edge roughness at aggressive feature pitches, imposing tight trade-offs between exposure dose and wafer throughput.",
        ),
    ),
    (
        "Battery Electrochemistry",
        (
            "Lithium-ion cells shuttle cations reversibly between layered transition-metal oxide cathodes and graphitic anodes across an organic liquid electrolyte.",
            "During initial formation cycles, a nanometer-scale solid electrolyte interphase passivates the anode surface, preventing ongoing solvent decomposition.",
            "Fast charging at sub-zero temperatures risks metallic lithium plating on graphite edges, permanently consuming active inventory and threatening internal shorts.",
            "Electrochemical impedance spectroscopy separates ohmic contact resistance, charge-transfer kinetics, and solid-state diffusion limits across frequency bands.",
            "Cell-balancing circuits bleed tiny currents from higher-voltage series modules near full charge so pack capacity is not limited by the weakest individual cell.",
        ),
    ),
    (
        "Atmospheric Lidar Sensing",
        (
            "Pulsed laser profilers measure backscattered photons against travel time to resolve vertical aerosol plumes, boundary-layer height, and thin cirrus cloud decks.",
            "Doppler wind lidar extracts radial air velocity from tiny frequency shifts in light scattered off suspended dust particles and air molecules.",
            "Differential absorption instruments fire paired wavelengths tuned on and off a trace-gas absorption line to quantify column water vapor or methane concentrations.",
            "Raman channels isolate weak inelastic scattering signatures from atmospheric nitrogen, providing direct extinction profiles without assuming fixed lidar ratios.",
            "Eye-safe near-infrared emitters paired with narrowband optical filters enable continuous daytime boundary-layer monitoring even under bright solar glare.",
        ),
    ),
    (
        "Medieval Watermill Engineering",
        (
            "Overshot wooden wheels capture gravitational potential energy directly inside descending buckets, achieving much higher efficiency than undershot paddles in steep valleys.",
            "Millponds and sluice gates regulated seasonal creek flows, storing overnight runoff so stone querns could grind grain steadily throughout dry late summers.",
            "Camshafts geared directly to horizontal waterwheel axles converted smooth rotational motion into rhythmic vertical strokes for fulling hammers and iron bellows.",
            "Dressing radial furrows cleanly across matched millstones drew kernels outward while shearing husks gently without overheating fine flour.",
            "Monastic estate surveys document dense chains of river mills whose tailraces had to be leveled carefully so downstream weirs never flooded upstream wheels.",
        ),
    ),
    (
        "Cryogenic Refrigeration",
        (
            "Dilution refrigerators reach millikelvin temperatures continuously by driving helium-three atoms across a phase boundary into a superfluid helium-four mixture.",
            "Multilayer aluminized mylar blankets and gold-plated copper radiation shields intercept room-temperature infrared heat leaks inside nested vacuum vessels.",
            "Low-thermal-conductivity niobium-titanium coaxial cables route microwave control signals into cold stages while minimizing parasitic heat conduction from warmer flanges.",
            "Pulse-tube cryocoolers eliminate moving displacers inside the cold head, sharply reducing mechanical vibration that disturbs sensitive superconducting resonators.",
            "Activated charcoal sorption pumps capture residual gas molecules at cryogenic temperatures, sustaining ultra-high vacuum across months-long laboratory runs.",
        ),
    ),
    (
        "Coastal Sediment Dynamics",
        (
            "Oblique ocean swells drive persistent longshore drift currents that transport millions of cubic meters of sand seasonally along exposed barrier islands.",
            "Constructing rigid stone groins traps sand updrift while starving down-drift beaches, frequently accelerating erosion along neighboring coastal bluffs.",
            "Estuarine tidal flats trap fine suspended silts during slack high water as salt-marsh cordgrass stems dampen wave orbital velocities near the bed.",
            "Bathymetric sonar surveys repeated after winter storm surges reveal offshore sandbars that later migrate shoreward during calmer summer wave climates.",
            "Managed realignment breaches aging agricultural levees selectively to restore natural intertidal wetlands capable of absorbing storm-surge energy.",
        ),
    ),
    (
        "Clock-Domain Crossing Design",
        (
            "Signals moving between asynchronous clock domains risk entering metastable latch states whenever data transitions violate the receiving flip-flop setup window.",
            "Two-stage synchronizer chains give unresolved metastable voltages an entire destination clock period to settle cleanly to a valid logic level.",
            "Multi-bit binary counters cannot safely cross domains directly because staggered bit delays create transient corrupt values; Gray encoding changes only one bit per step.",
            "Asynchronous first-in first-out buffers pair dual-port memory arrays with Gray-coded read and write pointers synchronized across opposing clock boundaries.",
            "Static structural linters flag reconvergent synchronized paths where independent jitter on two single-bit synchronizers can break logical correlation downstream.",
        ),
    ),
    (
        "Forest Mycorrhizal Networks",
        (
            "Symbiotic fungal hyphae extend far beyond fine tree root tips, scavenging immobile phosphorus and trace micronutrients from weathered forest mineral soils.",
            "In return for mineral nutrients and improved drought resilience, host trees allocate a substantial share of freshly fixed photosynthetic sugars below ground.",
            "Ectomycorrhizal fungi form dense mantles around conifer and oak root tips, whereas arbuscular varieties penetrate cortical cell walls in grasslands and maples.",
            "Isotope-tracing field trials reveal that soil moisture, litter chemistry, and canopy light strongly govern how fungal biomass distributes across mixed stands.",
            "Clear-cutting and severe soil compaction sever perennial hyphal networks, slowing natural seedling establishment until pioneer species recolonize the site.",
        ),
    ),
    (
        "Observability and Distributed Tracing",
        (
            "Structured telemetry correlates metrics, logs, and hierarchical span trees under shared trace identifiers so operators can isolate cross-service bottlenecks rapidly.",
            "Head-based sampling decides whether to record a trace at ingress, whereas tail-based buffering retains rare error traces and slow outliers after completion.",
            "High-cardinality labels such as individual session identifiers can explode time-series index memory unless aggregation pipelines roll up dimensions deliberately.",
            "Continuous stack profiling samples active call frames at low overhead in production, revealing unexpected lock contention or allocator hot spots without instrumentation.",
            "Exemplar links attach representative trace identifiers directly onto latency histogram buckets so engineers jump from macro dashboard spikes straight to root spans.",
        ),
    ),
)

CITIES: tuple[str, ...] = (
    "Zurich", "Delft", "Edinburgh", "Kyoto", "Gothenburg", "Trieste", "Halifax",
    "Grenoble", "Aarhus", "Lausanne", "Osaka", "Bergen", "Bologna", "Toulouse",
    "Ghent", "Stuttgart", "Dresden", "Bristol", "Heidelberg", "Turin", "Fukuoka",
    "Uppsala", "Innsbruck", "Antwerp", "Sendai", "Cork", "Basel", "Padua",
    "Freiburg", "Graz", "Leiden", "Nantes", "Porto", "Reykjavik", "Sapporo",
)

INSTITUTIONS: tuple[str, ...] = (
    "Northern Applied Mechanics Institute",
    "Central Systems Engineering Laboratory",
    "Maritime & Geophysical Survey Office",
    "Alpine Instrumentation Consortium",
    "Continental Metrology Directorate",
    "Pacific Computational Sciences Group",
    "Baltic Materials & Hydraulics Station",
    "Western Observatory Monograph Board",
    "Polytechnic Architecture Colloquium",
    "Midland Field Research Cooperative",
    "Atlantic Earth Systems Division",
    "Highland Structural Analysis Bureau",
    "Eastern Telemetry & Optics Center",
    "Danube Numerical Methods Working Group",
    "North Sea Acoustics & Cartography Unit",
    "Meridian Standards & Calibration Office",
)

JOURNALS: tuple[str, ...] = (
    "Annals of Applied Systems",
    "Journal of Quantitative Engineering",
    "Quarterly Review of Physical Instrumentation",
    "Transactions on Structured Computation",
    "Proceedings of Empirical Field Methods",
    "Monographs in Analytical Mechanics",
    "European Bulletin of Technical History",
    "Review of Transport and Network Dynamics",
    "International Notes on Precision Metrology",
    "Compendium of Environmental Observation",
)

DOC_KINDS: tuple[str, ...] = (
    "Field Report", "Technical Monograph", "Engineering Note", "Working Paper",
    "Survey Digest", "Laboratory Memo", "Colloquium Summary", "Analytical Brief",
    "Comparative Study", "Design Review", "Historical Commentary", "Methodological Essay",
)

LEAD_RESEARCHERS: tuple[str, ...] = (
    "Dr. H. Lindholm", "Prof. M. Takahashi", "E. V. Koster", "Dr. S. Pellegrini",
    "A. R. MacAllister", "Prof. C. Deschamps", "K. N. Sorensen", "Dr. T. Watanabe",
    "R. M. Alverez", "Prof. J. Brenner", "L. F. Okafor", "Dr. N. Kovacs",
    "P. D. Hendrickx", "Prof. Y. Nakamura", "G. H. Solberg", "Dr. V. Marinova",
    "I. B. Halvorsen", "Prof. D. Chatterjee", "M. A. Castellano", "Dr. F. Becker",
)

INSTRUMENTS: tuple[str, ...] = (
    "dual-channel differential profiler",
    "high-resolution optical interferometer",
    "calibrated thermal flux logger",
    "multi-stage digital spectrum analyzer",
    "phase-locked acoustic transponder",
    "synchronized hardware event counter",
    "automated pressure-compensated sensor array",
    "low-drift quartz reference oscillator",
    "wideband time-domain reflectometer",
    "portable laser triangulation rig",
)

METHODOLOGIES: tuple[str, ...] = (
    "cross-validated Monte Carlo resampling",
    "stratified longitudinal instrumentation",
    "blinded dual-site replication",
    "non-parametric quantile regression",
    "stepwise perturbation benchmarking",
    "controlled thermal-soak cycling",
    "spectral coherence decomposition",
    "factorial sensitivity sweeping",
    "piecewise spline interpolation",
    "paired baseline-versus-intervention logging",
)

OUTCOME_NOTES: tuple[str, ...] = (
    "variance narrowed noticeably once seasonal baseline drift was subtracted",
    "steady-state convergence required roughly double the warm-up interval predicted by first-order theory",
    "edge-case outliers clustered near abrupt boundary transitions rather than peak nominal loads",
    "secondary coupling effects became visible only after instrument quantization noise was halved",
    "independent replication across two separate facilities agreed within two standard errors",
    "residual hysteresis faded gradually after repeated conditioning cycles stabilized contact surfaces",
    "asymptotic scaling held closely across three orders of magnitude before saturation intervened",
    "reordering data acquisition pipelines removed systematic bias introduced by periodic polling",
    "calibration constants remained stable across ambient pressure swings throughout the campaign",
    "simplified reduced-order models matched full numerical simulations closely outside turbulent regimes",
)

COMMENTARY_TEMPLATES: tuple[str, ...] = (
    "During the {year} campaign in {city}, {researcher} recorded {samples} independent trials using a {instrument}, reporting a {pct:.1f} percent shift relative to earlier reference baselines.",
    "Subsequent auditing by the {institution} applied {methodology} across {batches} consecutive intervals and observed that {outcome}.",
    "Comparative tables published in {journal} (Volume {vol}, {year}) contrast {samples} field observations from {city} against controlled bench measurements.",
    "Engineering teams at {city} repeated the {year} assessment under {temp} degree ambient conditions and confirmed that {outcome}.",
    "In an addendum compiled by {researcher} for the {institution}, {methodology} reduced measurement dispersion by {pct:.1f} percent across {batches} test series.",
    "Archival logs covering {year_start} through {year} indicate that deploying a {instrument} lowered calibration overhead by {pct:.1f} percent during extended runs.",
    "A joint review from {city} and {city2} synthesized {samples} historical records, noting that {outcome}.",
    "Sensitivity tables prepared in {year} evaluated {batches} parameter sweeps with {methodology}, demonstrating stable operating margins around {metric} units.",
    "Practitioners collaborating with {researcher} remarked in {journal} that pairing a {instrument} with tighter staging protocols improved repeatability by {pct:.1f} percent.",
    "Longitudinal datasets gathered near {city} between {year_start} and {year} span {samples} logged segments and show that {outcome}.",
    "Technical appendices issued by the {institution} in {year} document {batches} distinct failure modes isolated via {methodology}.",
    "Bench comparisons conducted by {researcher} at {metric} nominal throughput highlighted clear trade-offs between peak efficiency and operational margin.",
    "Field engineers stationed in {city} cross-checked {samples} automated readings from a {instrument} against manual logs to verify zero systematic offset.",
    "Revisiting the {year_start} dataset with modern {methodology}, analysts in {city2} found that {outcome}.",
    "Workshop proceedings from {city} ({year}) emphasize that maintaining {batches} parallel monitoring channels prevents blind spots during transient excursions.",
    "Independent verification teams reporting in {journal} (Issue {vol}) measured a {pct:.1f} percent improvement after adopting refined staging rules.",
    "Calibration notebooks signed by {researcher} in {year} list {samples} baseline checkpoints collected with a {instrument} under low-vibration isolation.",
    "Operational summaries from the {institution} track {batches} multi-week campaigns and conclude that {outcome}.",
)

HEADER_TEMPLATES: tuple[str, ...] = (
    "Section {sec:04d} [{doc_kind}, {city}, {year}-{month:02d} — {domain}]:",
    "Section {sec:04d} ({domain} | {institution}, {year}, Folio {folio}):",
    "Entry {sec:04d} — {domain} ({doc_kind}, Series {series}, {year}):",
    "Part {sec:04d}: Notes on {domain} ({city} Colloquium, {year}):",
    "Excerpt {sec:04d} [{institution}, Vol. {vol}, {year} — {domain}]:",
    "Memo {sec:04d} ({domain}, Station {station}, {year}-{month:02d}):",
    "Survey {sec:04d} — {domain} ({city}, Revision {rev}, {year}):",
    "Study {sec:04d} [{journal}, Vol. {vol}, {year} — {domain}]:",
)


def _format_length_labels(target_len: int) -> tuple[str, str]:
    """Return `(lower_label, upper_label)` such as `('32k', '32K')` for 32768."""
    if target_len >= 1024 and target_len % 1024 == 0:
        k = target_len // 1024
        return f"{k}k", f"{k}K"
    if target_len >= 1000 and target_len % 1000 == 0:
        k = target_len // 1000
        return f"{k}k", f"{k}K"
    s = str(target_len)
    return s, s


def _make_needle(target_len: int, seed: int) -> str:
    """Return a deterministic unique passkey needle for `target_len`."""
    if seed == DEFAULT_SEED and target_len in CANONICAL_NEEDLES:
        return CANONICAL_NEEDLES[target_len]
    _, upper = _format_length_labels(target_len)
    digest = hashlib.sha256(f"qb2-niah-needle:{seed}:{target_len}".encode("utf-8")).digest()
    digits = 1000 + (int.from_bytes(digest[:4], "big") % 9000)
    return f"QB2-TASQ-{upper}-{digits:04d}"


def _parse_lengths(spec: str) -> list[int]:
    """Parse comma-separated target token lengths (accepts integers or `32k`/`64K`)."""
    out: list[int] = []
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        m = re.fullmatch(r"(\d+)([kK])?", tok)
        if not m:
            raise ValueError(f"Invalid target length specification: {raw!r}")
        val = int(m.group(1))
        if m.group(2):
            val *= 1024
        if val <= 0:
            raise ValueError(f"Target length must be positive, got: {val}")
        out.append(val)
    if not out:
        raise ValueError("No valid target lengths specified in --lengths")
    return out


def _prompt_rng(seed: int, target_len: int) -> random.Random:
    """Create an order-independent deterministic RNG for a `(seed, target_len)` pair."""
    digest = hashlib.sha256(f"qb2-niah-body:{seed}:{target_len}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


class _HaystackGenerator:
    """Stateful deterministic generator of diverse technical/essay sections."""

    def __init__(self, rng: random.Random) -> None:
        self._rng = rng
        self._sec_num = 1
        self._order: list[int] = []
        self._pos = 0
        self._last_topic = -1

    def _next_topic_idx(self) -> int:
        if self._pos >= len(self._order):
            self._order = list(range(len(BASE_TOPICS)))
            self._rng.shuffle(self._order)
            if len(self._order) > 1 and self._order[0] == self._last_topic:
                self._order[0], self._order[1] = self._order[1], self._order[0]
            self._pos = 0
        idx = self._order[self._pos]
        self._pos += 1
        self._last_topic = idx
        return idx

    def _make_commentary(self) -> str:
        r = self._rng
        tmpl = r.choice(COMMENTARY_TEMPLATES)
        year = r.randint(1968, 2024)
        year_start = max(1950, year - r.randint(3, 18))
        city = r.choice(CITIES)
        city2 = r.choice(CITIES)
        while city2 == city:
            city2 = r.choice(CITIES)
        return tmpl.format(
            year=year,
            year_start=year_start,
            city=city,
            city2=city2,
            institution=r.choice(INSTITUTIONS),
            journal=r.choice(JOURNALS),
            researcher=r.choice(LEAD_RESEARCHERS),
            instrument=r.choice(INSTRUMENTS),
            methodology=r.choice(METHODOLOGIES),
            outcome=r.choice(OUTCOME_NOTES),
            samples=r.randint(48, 4200),
            batches=r.randint(4, 36),
            vol=r.randint(3, 89),
            pct=r.uniform(1.4, 38.7),
            temp=r.randint(14, 38),
            metric=r.randint(120, 9800),
        )

    def next_section_parts(self) -> tuple[str, list[str]]:
        """Return `(header, sentences)` for the next diverse section."""
        r = self._rng
        sec = self._sec_num
        self._sec_num += 1

        domain, base_sents = BASE_TOPICS[self._next_topic_idx()]
        header_tmpl = r.choice(HEADER_TEMPLATES)
        header = header_tmpl.format(
            sec=sec,
            domain=domain,
            doc_kind=r.choice(DOC_KINDS),
            city=r.choice(CITIES),
            institution=r.choice(INSTITUTIONS),
            journal=r.choice(JOURNALS),
            year=r.randint(1965, 2025),
            month=r.randint(1, 12),
            folio=r.randint(10, 480),
            series=chr(ord("A") + r.randint(0, 11)) + str(r.randint(1, 9)),
            vol=r.randint(1, 95),
            station=r.randint(2, 64),
            rev=f"{r.randint(1, 6)}.{r.randint(0, 9)}",
        )

        # Pick 3 or 4 sentences from the topic in a seeded order and weave in
        # 1 or 2 uniquely parameterized commentary sentences.
        k_base = r.choice((3, 4, 4))
        chosen = list(r.sample(base_sents, k=min(k_base, len(base_sents))))
        n_comm = r.choice((1, 2))
        for _ in range(n_comm):
            insert_at = r.randint(1, len(chosen))
            chosen.insert(insert_at, self._make_commentary())
        return header, chosen


def _fill_haystack_half(
    tok: BpeDecoder,
    gen: _HaystackGenerator,
    budget: int,
    sep_len: int,
) -> tuple[list[str], int]:
    """Generate haystack sections whose token cost matches `budget` closely."""
    if budget <= sep_len:
        return [], 0

    blocks: list[str] = []
    used = 0

    while True:
        remaining = budget - used
        if remaining <= sep_len:
            break

        header, sentences = gen.next_section_parts()
        full_text = header + " " + " ".join(sentences)
        full_cost = len(tok.encode(full_text)) + sep_len

        if used + full_cost <= budget:
            blocks.append(full_text)
            used += full_cost
            continue

        # Partial final section: add whole sentences until closest to `budget`.
        best_text: str | None = None
        best_cost = 0
        best_err = abs(remaining)

        cur_parts = [header]
        for sent in sentences:
            cur_parts.append(sent)
            cand_text = " ".join(cur_parts)
            cand_cost = len(tok.encode(cand_text)) + sep_len
            err = abs(budget - (used + cand_cost))
            if err < best_err:
                best_err = err
                best_text = cand_text
                best_cost = cand_cost
            if used + cand_cost >= budget:
                break

        if best_text is not None:
            blocks.append(best_text)
            used += best_cost
        break

    return blocks, used


def build_niah_record(
    tok: BpeDecoder,
    target_len: int,
    depth: float,
    seed: int,
    name_override: str | None = None,
) -> dict[str, Any]:
    """Construct one NIAH JSONL record hitting `target_len` within ±64 tokens."""
    lower_label, _ = _format_length_labels(target_len)
    name = name_override or f"niah_{lower_label}"
    needle = _make_needle(target_len, seed)
    needle_para = (
        "IMPORTANT ARCHIVE RECORD: The secret QuietBox verification code for "
        f"this document is {needle}."
    )

    sep = "\n\n"
    sep_len = len(tok.encode(sep))
    base_content = sep.join((PREAMBLE, needle_para, QUESTION))
    base_ids = tok.format_chat(
        [{"role": "user", "content": base_content}],
        add_generation_prompt=True,
        thinking=False,
    )
    base_len = len(base_ids)
    total_budget = target_len - base_len
    if total_budget < 0:
        raise ValueError(
            f"target_len={target_len} is smaller than minimum prompt overhead ({base_len} tokens)"
        )

    rng = _prompt_rng(seed, target_len)
    gen = _HaystackGenerator(rng)

    prefix_budget = int(round(total_budget * depth))
    prefix_blocks, prefix_used = _fill_haystack_half(tok, gen, prefix_budget, sep_len)

    # Carry any small prefix rounding residual into suffix so errors do not accumulate.
    suffix_budget = max(0, total_budget - prefix_used)
    suffix_blocks, _ = _fill_haystack_half(tok, gen, suffix_budget, sep_len)

    def _assemble(pre: list[str], suf: list[str]) -> list[int]:
        parts = [PREAMBLE, *pre, needle_para, *suf, QUESTION]
        prompt = sep.join(parts)
        return tok.format_chat(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            thinking=False,
        )

    ids = _assemble(prefix_blocks, suffix_blocks)

    # Safety adjustment if a tokenizer's boundary behavior shifts count beyond tolerance.
    for _ in range(16):
        diff = len(ids) - target_len
        if abs(diff) <= MAX_LEN_TOLERANCE:
            break
        target_side = suffix_blocks if (suffix_blocks or depth < 1.0) else prefix_blocks
        if diff > 0 and target_side:
            target_side.pop()
        elif diff < 0:
            extra_blocks, _ = _fill_haystack_half(tok, gen, -diff, sep_len)
            if not extra_blocks:
                header, sents = gen.next_section_parts()
                target_side.append(header + " " + sents[0])
            else:
                target_side.extend(extra_blocks)
        else:
            break
        ids = _assemble(prefix_blocks, suffix_blocks)

    if abs(len(ids) - target_len) > MAX_LEN_TOLERANCE:
        raise RuntimeError(
            f"Prompt {name!r} length {len(ids)} missed target {target_len} by more than ±{MAX_LEN_TOLERANCE}"
        )

    return {
        "name": name,
        "target_len": target_len,
        "prompt_len": len(ids),
        "depth": depth,
        "needle": needle,
        "prompt_ids": ids,
    }


def run_generate(ns: argparse.Namespace) -> int:
    if ns.out is None:
        print("error: --generate requires --out FILE.jsonl", file=sys.stderr)
        return 2
    if not (0.0 <= ns.depth <= 1.0):
        print(f"error: --depth must be in [0.0, 1.0], got {ns.depth}", file=sys.stderr)
        return 2

    try:
        lengths = _parse_lengths(ns.lengths)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    tok = load_decoder(ns.tokenizer)
    out_path: Path = ns.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_names: dict[str, int] = {}
    records: list[dict[str, Any]] = []
    for target_len in lengths:
        lower_label, _ = _format_length_labels(target_len)
        base_name = f"niah_{lower_label}"
        count = seen_names.get(base_name, 0)
        seen_names[base_name] = count + 1
        name_override = base_name if count == 0 else f"{base_name}_{count + 1}"

        rec = build_niah_record(
            tok,
            target_len=target_len,
            depth=ns.depth,
            seed=ns.seed,
            name_override=name_override,
        )
        records.append(rec)

    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

    print(f"Wrote {len(records)} NIAH prompt(s) to {out_path}")
    print(f"{'name':<14} {'target_len':>10} {'prompt_len':>10} {'delta':>7} {'depth':>6}  {'needle'}")
    print("-" * 72)
    for rec in records:
        delta = rec["prompt_len"] - rec["target_len"]
        print(
            f"{rec['name']:<14} {rec['target_len']:>10d} {rec['prompt_len']:>10d} "
            f"{delta:>+7d} {rec['depth']:>6.2f}  {rec['needle']}"
        )
    return 0


def _collapse_snippet(text: str, max_chars: int = 48) -> str:
    flat = " ".join(text.split())
    if len(flat) <= max_chars:
        return flat
    return flat[: max_chars - 3] + "..."


def run_grade(ns: argparse.Namespace) -> int:
    out_path: Path = ns.grade
    prompts_path: Path | None = ns.prompts

    if prompts_path is None:
        print("error: --grade requires --prompts PROMPTS.jsonl", file=sys.stderr)
        return 2
    if not out_path.is_file():
        print(f"error: output JSONL not found: {out_path}", file=sys.stderr)
        return 2
    if not prompts_path.is_file():
        print(f"error: prompts JSONL not found: {prompts_path}", file=sys.stderr)
        return 2

    prompts_by_name: dict[str, dict[str, Any]] = {}
    prompts_list: list[dict[str, Any]] = []
    for line in prompts_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        prompts_list.append(rec)
        if "name" in rec:
            prompts_by_name[str(rec["name"])] = rec

    tok = load_decoder(ns.tokenizer)

    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(out_path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        name = str(r.get("name", f"row_{idx}"))
        pref = prompts_by_name.get(name)
        if pref is None and idx < len(prompts_list):
            pref = prompts_list[idx]

        needle = str(pref.get("needle", "")) if pref is not None else str(r.get("needle", ""))

        if isinstance(r.get("prompt_ids"), list):
            prompt_len = len(r["prompt_ids"])
        elif "prompt_len" in r:
            prompt_len = int(r["prompt_len"])
        elif pref is not None and "prompt_len" in pref:
            prompt_len = int(pref["prompt_len"])
        elif pref is not None and isinstance(pref.get("prompt_ids"), list):
            prompt_len = len(pref["prompt_ids"])
        else:
            prompt_len = 0

        gen_ids = r.get("ids")
        if gen_ids is None:
            gen_ids = r.get("gen_ids")
        if gen_ids is None:
            gen_ids = r.get("output_ids")

        if isinstance(gen_ids, list):
            text_clean = tok.decode(gen_ids, skip_special=True)
            text_raw = tok.decode(gen_ids, skip_special=False)
            n_gen = len(gen_ids)
        elif "text" in r:
            text_clean = str(r["text"])
            text_raw = text_clean
            n_gen = 0
        else:
            text_clean = ""
            text_raw = ""
            n_gen = 0

        prefill_ms = float(r.get("prefill_ms", 0.0))
        if r.get("prefill_tps") is not None:
            prefill_tps = float(r["prefill_tps"])
        elif prefill_ms > 0.0 and prompt_len > 0:
            prefill_tps = 1000.0 * float(prompt_len) / prefill_ms
        else:
            prefill_tps = 0.0

        decode_ms = float(r.get("decode_ms", 0.0))
        if r.get("decode_tps") is not None:
            decode_tps = float(r["decode_tps"])
        elif decode_ms > 0.0 and n_gen > 1:
            decode_tps = 1000.0 * float(n_gen - 1) / decode_ms
        else:
            decode_tps = 0.0

        found = bool(needle) and ((needle in text_clean) or (needle in text_raw))
        display_text = text_clean if (ns.skip_special or text_clean.strip()) else text_raw
        if not ns.skip_special and not text_clean.strip() and text_raw.strip():
            display_text = text_raw

        rows.append(
            {
                "name": name,
                "prompt_len": prompt_len,
                "prefill_ms": prefill_ms,
                "prefill_tps": prefill_tps,
                "decode_ms": decode_ms,
                "decode_tps": decode_tps,
                "found": found,
                "snippet": _collapse_snippet(display_text),
            }
        )

    header = (
        f"{'name':<14} {'prompt_len':>10} {'prefill_ms':>11} {'prefill_tps':>12} "
        f"{'decode_ms':>10} {'decode_tps':>11} {'needle_found':>12}  {'snippet'}"
    )
    print(header)
    print("-" * max(len(header) + 28, 120))
    for row in rows:
        status = "PASS" if row["found"] else "FAIL"
        print(
            f"{row['name']:<14} {row['prompt_len']:>10d} {row['prefill_ms']:>11.1f} "
            f"{row['prefill_tps']:>12.1f} {row['decode_ms']:>10.1f} "
            f"{row['decode_tps']:>11.2f} {status:>12}  {row['snippet']}"
        )

    print("-" * max(len(header) + 28, 120))
    n_tot = len(rows)
    n_pass = sum(1 for row in rows if row["found"])
    pf_vals = [row["prefill_tps"] for row in rows if row["prefill_tps"] > 0.0]
    dec_vals = [row["decode_tps"] for row in rows if row["decode_tps"] > 0.0]
    avg_pf = (sum(pf_vals) / len(pf_vals)) if pf_vals else 0.0
    avg_dec = (sum(dec_vals) / len(dec_vals)) if dec_vals else 0.0
    pct = (100.0 * n_pass / n_tot) if n_tot else 0.0
    print(
        f"NIAH SUMMARY: {n_pass}/{n_tot} PASS ({pct:.1f}%) | "
        f"avg prefill_tps={avg_pf:.1f} tok/s | avg decode_tps={avg_dec:.2f} tok/s"
    )
    return 0


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate and grade long-context NIAH prompts for ModuQB2.",
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--generate",
        action="store_true",
        help="Generate deterministic long-context NIAH prompt JSONL",
    )
    mode.add_argument(
        "--grade",
        type=Path,
        metavar="OUT.jsonl",
        help="Grade engine output JSONL against --prompts PROMPTS.jsonl",
    )
    ap.add_argument(
        "--tokenizer",
        default=DEFAULT_TOKENIZER,
        metavar="DIR",
        help=f"Tokenizer directory or vocab JSON (default: {DEFAULT_TOKENIZER})",
    )
    ap.add_argument(
        "--lengths",
        default=DEFAULT_LENGTHS,
        metavar="LIST",
        help=f"Comma-separated target prompt token lengths for --generate (default: {DEFAULT_LENGTHS})",
    )
    ap.add_argument(
        "--depth",
        type=float,
        default=DEFAULT_DEPTH,
        metavar="FLOAT",
        help=f"Needle insertion depth fraction 0.0..1.0 for --generate (default: {DEFAULT_DEPTH:.2f})",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="FILE.jsonl",
        help="Output JSONL file path for --generate",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic RNG seed for --generate (default: {DEFAULT_SEED})",
    )
    ap.add_argument(
        "--prompts",
        type=Path,
        default=None,
        metavar="PROMPTS.jsonl",
        help="Prompts JSONL file containing reference needles for --grade",
    )
    ap.add_argument(
        "--skip-special",
        action="store_true",
        help="Always strip special/control tokens from decoded snippets in --grade",
    )
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    ns = parse_args(sys.argv[1:] if argv is None else argv)
    if ns.generate:
        return run_generate(ns)
    return run_grade(ns)


if __name__ == "__main__":
    raise SystemExit(main())
