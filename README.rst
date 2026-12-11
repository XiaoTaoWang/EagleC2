EagleC2
=======
Chromatin interaction assays are promising approaches for detecting structural variations (SVs),
but comprehensive identification of SVs from these data remains challenging. Here, we present EagleC2,
a framework combining a lightweight fully convolutional network and ensemble learning for efficient
genome-wide SV detection at bin sizes as small as 10 bp. Using EagleC2, we assess how assay choice and
sequencing depth affect SV detection across resolutions.

We show that EagleC2 recognizes complex SVs and
achieves substantially higher precision and recall than existing Hi-C-based methods. Using intact Hi-C data
from karyotypically normal cells, EagleC2 detects germline SVs involving fragments as short as approximately 100 bp.
EagleC2 also identifies additional SVs missed by whole-genome sequencing callers, particularly in repetitive regions.

Applied to glioblastoma single-cell Hi-C, EagleC2 reveals SV-defined subpopulations and treatment-associated changes
in cell composition and extrachromosomal DNA (ecDNA) profiles. Together, EagleC2 provides a general and scalable framework
for comprehensive SV detection and extends the SV detection capabilities of chromatin interaction assays to subkilobase scales.

Unique features of EagleC2
==========================
Compared with the original EagleC, EagleC2 has the following unique features:

- EagleC2 is able to detect non-canonical SVs, including fine-scale complex rearrangements
  (multiple SVs clustered within a local window) and fusions involving extremely small fragments
- EagleC2 offers a rapid evaluation mode for accurately screening predefined SV lists
- EagleC2 supports arbitrary resolutions, without requiring model re-training for each resolution
- EagleC2 enables subkilobase SV detection at Hi-C bin sizes as small as 10 bp
- EagleC2 enables fast genome-wide SV prediction on large Hi-C datasets without the need for
  distributed computing across multiple nodes
- EagleC2 supports both CPU and GPU inference

Navigation
==========
- `Installation`_
- `Download pre-trained models`_
- `Overview of the commands`_
- `Quick start`_
- `Post-processing and filtering of SV predictions`_
- `Visualize local contact patterns around SV breakpoints`_
- `Evaluation of predefined SVs`_
- `Single-cell SV scoring`_

Installation
============
EagleC2 and all required dependencies can be installed using `mamba <https://github.com/conda-forge/miniforge>`_
and `pip <https://pypi.org/project/pip/>`_.

After installing *mamba* on Linux, create a conda environment and install EagleC2.

.. code-block:: bash

    conda config --add channels defaults
    conda config --add channels bioconda
    conda config --add channels conda-forge
    mamba create -n EagleC2 python=3.11 pip
    mamba activate EagleC2
    pip install cooler==0.9 numpy==1.26.4 scipy==1.17 numba==0.64 joblib==1.5 scikit-learn==1.8 tensorflow[and-cuda]==2.17 keras==3.6
    pip install eaglec

This will install the core dependencies required to run EagleC2.

The visualization module uses *matplotlib*. Add *pyBigWig* to plot signals from
BigWig files.

.. code-block:: bash

    mamba install matplotlib=3.9 pybigwig=0.3

Install *pyensembl* to use the gene fusion annotation module.

.. code-block:: bash

    mamba install pyensembl=2.3

On Apple Silicon, use the following commands to install EagleC2 and its dependencies.

.. code-block:: bash

    conda config --add channels defaults
    conda config --add channels bioconda
    conda config --add channels conda-forge
    mamba clean --all
    mamba create -n EagleC2gpu python=3.11 pip numpy=1.26 scipy=1.17 numba=0.64 joblib=1.5 scikit-learn=1.8
    mamba activate EagleC2gpu
    pip install --no-cache-dir numpy==1.26.4 pandas==3.0.6 cooler==0.9.3 tensorflow==2.17.0 keras==3.6.0 tensorflow-metal==1.1.0
    pip install eaglec

Similarly, if you would like to use the visualization or gene fusion annotation modules
on macOS, please install *matplotlib*, *pyBigWig*, and *pyensembl* as described above.

Download pre-trained models
===========================
Before proceeding, please download the pre-trained `models <https://www.jianguoyun.com/p/DWhJeUsQh9qdDBjVpoEGIAA>`_ for EagleC2.

Unlike EagleC, which relied on separate models trained for specific resolutions
(e.g., 5 kb, 10 kb, 50 kb, and 500 kb) and sequencing depths, EagleC2 was trained
on a unified dataset that integrates samples across a wide range of resolutions
and depths. This allows for seamless application to data at arbitrary resolutions
and sequencing depths, without the need for model re-training.

Overview of the commands
========================
EagleC2 is distributed with eight command-line tools. You can ``command [-h]`` in a
terminal window to view the basic usage of each command.

- predictSV

  *predictSV* is the core command for predicting SVs from chromatin contact maps.

  Required inputs:

  1. Path to a .mcool file – This is a multi-resolution format for storing contact
     matrices. See `cooler <https://github.com/open2c/cooler>`_ for details. If you only have
     .hic files (see `Juicer <https://github.com/aidenlab/juicer>`_), you can convert them
     to .mcool using `hic2cool <https://github.com/4dn-dcic/hic2cool>`_ or `HiClift <https://github.com/XiaoTaoWang/HiCLift>`_.
  2. Path to the folder containing the pre-trained stage-2 models.
  
  Output:

  The predicted SVs will be written to a tab-separated .txt file with 14 columns.

  - Breakpoint coordinates (chrom1, pos1, chrom2, pos2)
  - Probability values for each SV type (++, +-, -+, --, ++/--, and +-/-+)
  - The resolution of the contact matrix from which the SV was originally predicted
  - The fine-mapped resolution of the reported breakpoints
  - ``info``, containing gap counts, chromosome-boundary flags, and FCN and refinement scores
  - ``support_probabilities``, containing recorded support scores as comma-separated
    ``resolution:probability`` pairs

- plot-SVbreaks

  Plots a local contact map centered on the provided SV breakpoint coordinates. For
  intra-chromosomal SVs, contact counts will be distance-normalized. All contact matrices will
  be min-max scaled to the range [0, 1]. The plotted coordinates are in Mb.

  The input breakpoint coordinates should follow the format: "chrom1,pos1,chrom2,pos2".

  This is useful for visually checking whether the expected contact patterns are present
  around SV breakpoints, including those identified by short-read or long-read whole-genome
  sequencing methods.

- filterSV

  Filters the predicted SVs based on support probabilities across resolutions and other criteria.

- evaluateSV

  Evaluates a predefined list of SVs using EagleC2 models.

- reformatSV

  Reformats the output from *predictSV* into a format compatible with `NeoLoopFinder <https://github.com/XiaoTaoWang/NeoLoopFinder>`_.
  
- annotate-gene-fusion

  Annotates gene fusion events for a list of SV breakpoints.

- plot-interSVs

  Plots a contact map for a specified set of chromosomes, with predicted SVs marked.

- plot-intraSVs

  Plots a contact map for a specified genomic region, with predicted SVs marked.

As the commands *annotate-gene-fusion*, *plot-interSVs*, and *plot-intraSVs* are directly
inherited from the original EagleC, this documentation does not cover them in detail. For
more information, please refer to the orignal `EagleC documentation <https://github.com/XiaoTaoWang/EagleC>`_

Quick Start
===========
The following steps will guide you through the process of using EagleC2. All
commands below are expected to be executed in a terminal window.

1. Unzip the pre-trained models
-------------------------------
Place the downloaded pre-trained models in your working directory and unzip the archive.

.. code-block:: bash

    unzip EagleC2-models.zip

2. Download the test dataset
-----------------------------
Download the test dataset `FY1199.used_for_SVpredict.mcool <https://www.jianguoyun.com/p/DYoL0UgQh9qdDBjdpoEGIAA>`_,
which contains ~18 million contact pairs. This dataset is derived from FY1199,
a human lymphoblastoid cell line with a known balanced inter-chromosomal translocation
between chromosomes 11 and 22 (46,XY,t(11;22)(q23.3;q11.2)). Place the file in the
same directory as the pre-trained models.

3. Run the SV prediction command
--------------------------------
Run *predictSV* on the test Hi-C dataset.

.. code-block:: bash

    predictSV --mcool FY1199.used_for_SVpredict.mcool --model-path EagleC2-models \
              --scan-resolutions 50000,100000 --refine-resolutions 25000,50000,100000 \
              --chroms 4 11 22 --balance-type ICE -g hg38 -p 8 \
              -O FY1199_EagleC2_chr4_chr11_chr22

Use the help option to see a description of each parameter.

.. code-block:: bash

    predictSV -h

What happens when you run the above command
-------------------------------------------
This command performs SV prediction on ICE-normalized contact matrices for chromosomes
4, 11, and 22, including their intra- and inter-chromosomal interactions. It scans at
50 kb and 100 kb, as specified by ``--scan-resolutions``. A stage-1 FCN selects
candidate loci using ``--candidate-cutoff`` (default 0.25), and the stage-2 ensemble
classifies them using ``--sv-cutoff`` (default 0.2).

After redundant predictions across resolutions are removed, coarser SV calls can be
progressively refined at finer resolutions using ``--sv-cutoff``. In this example, a
100 kb call can be refined at 50 kb and then at 25 kb. The 25 kb matrix is used for
refinement. The ``--refine-resolutions`` list must include all scanning resolutions.

Preprocessing uses up to 8 CPU processes by default (set via ``-p``). If a GPU is available and
the ``--cpu`` flag is not set, model inference will run on the GPU.

Output interpretation
---------------------
After approximately 3 minutes (depending on your machine), the predicted SVs are
written to "FY1199_EagleC2_chr4_chr11_chr22.SV_calls.txt" in your working directory.
This run reported 4 SVs. View the output with ``cat``.

.. code-block:: bash

    cat FY1199_EagleC2_chr4_chr11_chr22.SV_calls.txt

Two records from the output are shown below.

.. code-block:: text

    chrom1	pos1	chrom2	pos2	++	+-	-+	--	++/--	+-/-+	original resolution	fine-mapped resolution	info	support_probabilities
    chr4	52200000	chr4	64400000	0.5005	2.282e-08	2.651e-08	5.534e-12	1.031e-09	4.563e-11	100000	100000	0,0,0,0,0.692,	100000:0.5004878
    chr11	116800000	chr22	20300000	2.652e-23	8.813e-16	1.843e-10	3.581e-23	1.745e-24	1	100000	25000	0,0,0,0,0.7402,0.9953	100000:1,50000:1,25000:0.995336

The ``original resolution`` column gives the resolution at which an SV was initially
predicted. The ``fine-mapped resolution`` column gives the resolution of the reported
breakpoint coordinates. The ``support_probabilities`` column lists the recorded
support scores at different resolutions.

The known balanced translocation between chromosomes 11 and 22 has an original
resolution of 100 kb and a fine-mapped resolution of 25 kb, with recorded support
at 100 kb, 50 kb, and 25 kb. Both calls shown above are visualized below.

.. note::
    Valid Options for the ``--balance-type`` parameter are "ICE", "CNV" and "Raw".

    - Use "Raw" to process unnormalized contact matrices.
    - Use "ICE" only if your matrices have been balanced with `cooler balance <https://cooler.readthedocs.io/en/latest/cli.html#cooler-balance>`_.
    - Use "CNV" only if your matrices have been CNV-corrected using ``correct-cnv`` from the `NeoLoopFinder <https://github.com/XiaoTaoWang/NeoLoopFinder>`_ toolkit.
    
    Different normalization strategies may yield slightly different results. For best
    sensitivity, we recommend running *predictSV* on all three types of contact matrices
    (Raw, CNV, and ICE) and merging the results.

    All key parameters that may affect the sensitivity and specificity of SV prediction
    are configurable via command-line options. For details, please refer to the help
    message of the *predictSV* command by running ``predictSV -h``.
  
.. note::
    During prediction, intermediate files will be stored in a hidden folder named ".eaglec2"
    within your working directory. You may remove this folder after the process completes to
    free up disk space.

Prediction commands used in the paper
-------------------------------------
For the BT-474 MboI Hi-C dataset, we used the following command with CNV-corrected
contact matrices. The same parameters were used for HCC1954 and MCF7 with their
respective MboI .mcool inputs and output prefixes.

.. code-block:: bash

    predictSV --mcool BT474_MboI.mcool -O BT474_CNV_allres \
              --scan-resolutions 1000,2000,5000,10000,25000,50000,100000,250000,500000,1000000 \
              --refine-resolutions 1000,2000,5000,10000,25000,50000,100000,250000,500000,1000000 \
              --balance-type CNV -g hg38 --candidate-cutoff 0.25 --sv-cutoff 0.15 -p 24

We used ICE-normalized contact matrices for the HCC1954 Arima Hi-C dataset.

.. code-block:: bash

    predictSV --mcool HCC1954-Arima-allReps-filtered.mcool -O HCC1954-Arima-allReps-filtered_ICE \
              --scan-resolutions 500,1000,2000,5000,10000,25000,50000,100000,250000,500000,1000000 \
              --refine-resolutions 500,1000,2000,5000,10000,25000,50000,100000,250000,500000,1000000 \
              --balance-type ICE -g hg38 --candidate-cutoff 0.25 --sv-cutoff 0.15 -p 24

We used ICE-normalized contact matrices for the GM12878 intact Hi-C dataset.

.. code-block:: bash

    predictSV --mcool GM12878-intactHiC.mcool -O GM12878-intactHiC_ICE \
              --scan-resolutions 10,20,50,100,200,500,1000,2000,5000,10000,25000,50000,100000,250000,500000,1000000 \
              --refine-resolutions 10,20,50,100,200,500,1000,2000,5000,10000,25000,50000,100000,250000,500000,1000000 \
              --balance-type ICE -g hg38 --candidate-cutoff 0.25 --sv-cutoff 0.15 -p 12

For the GBM39 single-cell Hi-C dataset, we predicted SVs from ICE-normalized
pseudo-bulk contact matrices.

.. code-block:: bash

    predictSV --mcool GBM39-pseudo-bulk.mcool -O GBM39-pseudo-bulk \
              --scan-resolutions 5000,10000,25000,50000,100000,250000,500000,1000000 \
              --refine-resolutions 5000,10000,25000,50000,100000,250000,500000,1000000 \
              --balance-type ICE -g hg38 --candidate-cutoff 0.25 --sv-cutoff 0.15 -p 8

Post-processing and filtering of SV predictions
===============================================
To filter the results further, use *filterSV*. This command takes the .txt file
generated by *predictSV*, including the ``support_probabilities`` column, and outputs
a .txt file in the same format containing the SVs that pass the filtering criteria.

Download the `Figure 4 example SV calls
<manuscript_analysis/Figure4/data/inputs/HCC1954-Arima-allReps-filtered_ICE.SV_calls.txt>`_
to your working directory.

.. code-block:: bash

    filterSV -i HCC1954-Arima-allReps-filtered_ICE.SV_calls.txt \
        -o HCC1954-Arima-allReps-filtered_ICE.SV_calls.filtered.txt \
        --high-res 1000 --high-res-cutoff 0.5 \
        --low-res-cutoff 0.5 --low-res-min-support 3 \
        --min-span-length 5000

In this example:

- SVs fine-mapped at 1 kb or finer require at least one support at 1 kb or finer
  with a probability of at least 0.5.
- SVs fine-mapped at coarser resolutions require at least three distinct
  support resolutions, each with a probability of at least 0.5.
- Intra-chromosomal SVs must span more than 5 kb between their breakpoints.

The default gap and chromosome-boundary filters also apply. This example retains
1,029 of the 6,198 input SVs.

Without ``--high-res``, the high-resolution threshold defaults to 5 kb. Both
probability cutoffs default to 0.5, and ``--low-res-min-support`` defaults to 3.
The span filter is disabled unless specified. By default, ``--max-gap`` is 2,
and SVs flagged near a chromosome boundary are excluded unless
``--keep-boundary-svs`` is used.

Visualize local contact patterns around SV breakpoints
======================================================
To assess the quality of predicted SVs, you can visualize the local contact
patterns around the breakpoints using the *plot-SVbreaks* command.
Specify the output filename with ``-O``.

For example, the following command plots the contact map centered on the breakpoints
of the known balanced translocation in FY1199 at 25 kb resolution (see panel a).

.. code-block:: bash

    plot-SVbreaks --cool-uri FY1199.used_for_SVpredict.mcool::resolutions/25000 \
                  --balance-type ICE --breakpoint-coords chr11,116800000,chr22,20300000 \
                  --window-width 15 -O chr11_116800000_chr22_20300000.25kb.png --dpi 800

Similarly, this command visualizes the contact patterns around the breakpoints of an
example intra-chromosomal SV in FY1199 at 100 kb resolution (see panel b).

.. code-block:: bash

    plot-SVbreaks --cool-uri FY1199.used_for_SVpredict.mcool::resolutions/100000 \
                  --balance-type ICE --breakpoint-coords chr4,52200000,chr4,64400000 \
                  --window-width 15 -O chr4_52200000_chr4_64400000.100kb.png --max-value 1 --dpi 800

Both maps show 31 x 31 bins. The chromosome labels show the unit (Mb), and the
numbers at the edges give the exact coordinates of each plotted window.

The balanced translocation exhibits a clear butterfly-shaped contact pattern, consistent
with the "+-/-+" SV type. The intra-chromosomal SV displays a strong interaction block
in the upper-left quadrant, consistent with the "++" SV type.

.. image:: ./images/SVbreaks.png
        :align: center
        :scale: 30%

Evaluation of predefined SVs
============================
To evaluate a predefined list of SVs using EagleC2 models, the *evaluateSV* command can be used.
This command takes as input the paths to a .mcool file, a folder containing pre-trained models,
and a .txt file with breakpoint coordinates, and outputs a .txt file containing the evaluation
results.

To demonstrate its usage, download the example SV file (`HCC1954-SVs.txt <https://www.jianguoyun.com/p/DfffNUkQh9qdDBiv-oIGIAA>`_, which contains a
subset of SVs identified from WGS in HCC1954 cells) and the HCC1954 Arima Hi-C `.mcool <https://www.jianguoyun.com/p/DflNa78Qh9qdDBjz-YIGIAA>`_ file.

.. code-block:: bash

    head HCC1954-SVs.txt

.. code-block:: text

    chr2	131643352	chr7	44807635
    chr21	41391239	chr8	120011960
    chr16	34171022	chr20	30928661
    chr22	32887577	chr5	116559449
    chr5	118443982	chr8	109240006

The input SV file should contain breakpoint coordinates: chrom1, pos1, chrom2, and pos2 in the first
four columns, separated by tabs or spaces. The file may include additional columns, but they will be
ignored during evaluation. 

Run *evaluateSV* with the downloaded files.

.. code-block:: bash

    evaluateSV -i HCC1954-SVs.txt -m HCC1954-Arima-allReps-filtered.mcool -O HCC1954-SVs.EagleC2 \
               --model-path EagleC2-models --resolutions 5000,10000,50000 --balance-type Raw

This command evaluates the SVs using raw contact signals at 5 kb, 10 kb, and 50 kb resolutions.

After a few minutes, the results will be written to a .txt file named "HCC1954-SVs.EagleC2.txt" in
your working directory. Preview the results with ``head``.

.. code-block:: bash

    head -5 HCC1954-SVs.EagleC2.txt

.. code-block:: text

    chrom1	pos1	chrom2	pos2	strand	probability	resolution
    chr2	131643352	chr7	44807635	++/--	2.068e-08	50000
    chr2	103773984	chr7	148264670	++	3.948e-07	50000
    chr2	157420649	chr7	111890623	-+	3.604e-06	50000
    chr2	33059444	chr7	65078783	++	2.649e-06	50000

This output file contains 7 columns. For each SV and at each specified resolution, the following
information is reported:

- Breakpoint coordinates (same as the first four columns of the input file)
- SV type with the highest probability (one of: ++, +-, -+, --, ++/--, or +-/-+)
- Corresponding probability score
- Resolution at which the SV was evaluated

At each resolution, *evaluateSV* scores 31 x 31 bin windows and searches within 3 bins
of each input breakpoint by default (controlled by ``--search-buffer``). An SV is
reported at a resolution when a valid window is available. The output may include SVs
with very low probability scores.

Single-cell SV scoring
======================

The `single-cell scoring script <manuscript_analysis/score-single-cell.py>`_
scores candidate SVs by dividing observed by expected Hi-C contacts in a window
around each breakpoint pair.

The single-cell ``.mcool`` file must contain all requested resolutions.
Provide a headerless, tab-separated SV list with four columns in the order
``chrom1 chrom2 pos1 pos2``.

.. code-block:: text

    chr5   chr5   24710000  23040000
    chr14  chr14  27125000  27065000
    chr12  chr3   68400000  11700000
    chr12  chr4   68500000  159250000

Run the command from the repository root directory.
Give separate comma-separated bin sizes in bp for intra- and inter-chromosomal SVs.

.. code-block:: bash

    python manuscript_analysis/score-single-cell.py \
        --mcool cell.mcool \
        --sv-list svs.txt \
        --intra-res 50000,100000,250000 \
        --inter-res 100000,250000 \
        --output sv_scores.txt

The output ``sv_scores.txt`` is a tab-separated file with a header. It preserves
the four input columns and row order and adds score columns for the requested
intra- and inter-chromosomal resolutions. Columns for the other SV type are
blank. Undefined scores are written as ``NaN``.

.. code-block:: text

    chrom1  chrom2  pos1      pos2       intra_score_50000  intra_score_100000  intra_score_250000  inter_score_100000  inter_score_250000
    chr5    chr5    24710000  23040000   4.163              1.483               1.145
    chr14   chr14   27125000  27065000   0.683              0.727               0.677
    chr12   chr3    68400000  11700000                                                              1.892               2.517
    chr12   chr4    68500000  159250000                                                             0.000               0.839
