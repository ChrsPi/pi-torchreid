.. _datasets:

Datasets
=========

Here we provide a comprehensive guide on how to prepare the datasets.

Suppose you want to store the reid data in a directory called "path/to/reid-data/", you need to specify the ``root`` as *root='path/to/reid-data/'* when initializing ``DataManager``. Below we use ``$REID`` to denote "path/to/reid-data".

Please refer to :ref:`torchreid_data` for details regarding the arguments.


.. note::
    Datasets marked with :math:`\dagger` are downloaded by the library when their folder does not exist yet. This only works while the original server is up, see the table below. If a download fails, it leaves an empty folder behind, which stops further attempts (except for University-1652); put the files there by hand.


.. note::
    The keys to use specific datasets are enclosed in the parantheses beside the datasets' names.


.. note::
    You are suggested to use the provided names for dataset folders such as "market1501" for Market1501 and "cuhk03" for CUHK03 when doing the manual setup, otherwise you need to modify the source code accordingly (i.e. the ``dataset_dir`` attribute).

The library does not host or mirror any dataset. The links below point to the original sources and were checked in December 2026. Several no longer work, and we do not know of an official replacement for those. If you get a copy from somewhere else, check its license, and compare the number of identities and images that the library prints with the *Dataset statistics* in the class documentation (:ref:`torchreid_data`).

====================  ==========  ========================================================
Dataset               Automatic   Original source, December 2026
====================  ==========  ========================================================
Market1501            fails       Gone: server does not answer, project domain is parked
CUHK01, 02, 03        no          Page answered "no access from here"
MSMT17                no          By e-mail, with a signed agreement
VIPeR                 fails       Server certificate cannot be verified
GRID                  works       Available
SenseReID             no          Google Drive, asks for a Google sign-in
QMUL-iLIDS            fails       Gone: file not found
PRID                  no          Page available
CUHKSYSU              no          Google Drive copy available
University-1652       works       Google Drive copy available (8.6 GB)
VeRi-CARLA            no          Page available
====================  ==========  ========================================================

"Works" means that the server offered the file. The archives were not downloaded in full.

.. contents::
   :local:


Image Datasets
--------------

Market1501 :math:`^\dagger` (``market1501``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
- Create a directory named "market1501" under ``$REID``.
- Extract your copy of "Market-1501-v15.09.15.zip" there. The server used by the automatic download no longer answers, the domain of the original project page (liangzheng.org) is now a parked page, and we know of no official replacement.
- The data structure should look like

.. code-block:: none
    
    market1501/
        Market-1501-v15.09.15/
            query/
            bounding_box_train/
            bounding_box_test/

- To use the extra 500K distractors (i.e. Market1501 + 500K), extract "distractors_500k.zip" under "market1501/Market-1501-v15.09.15" and set ``market1501_500k=True`` in ``ImageDataManager``. The original link for this file is gone too.


CUHK03 (``cuhk03``)
^^^^^^^^^^^^^^^^^^^^^
- Install the packages that read the original release: ``uv sync --extra cuhk03``, or ``pip install h5py imageio``.
- Create a folder named "cuhk03" under ``$REID``.
- Download the dataset to "cuhk03/" from http://www.ee.cuhk.edu.hk/~xgwang/CUHK_identification.html and extract "cuhk03_release.zip", resulting in "cuhk03/cuhk03_release/".
- Download the new split (767/700) from `person-re-ranking <https://github.com/zhunzhong07/person-re-ranking/tree/master/evaluation/data/CUHK03>`_. What you need are "cuhk03_new_protocol_config_detected.mat" and "cuhk03_new_protocol_config_labeled.mat". Put these two mat files under "cuhk03/".
- The data structure should look like

.. code-block:: none
    
    cuhk03/
        cuhk03_release/
        cuhk03_new_protocol_config_detected.mat
        cuhk03_new_protocol_config_labeled.mat


- In the default mode, we load data using the new split (767/700). If you wanna use the original (20) splits (1367/100), please set ``cuhk03_classic_split`` to True in ``ImageDataManager``. As the CMC is computed differently from Market1501 for the 1367/100 split (see `here <http://www.ee.cuhk.edu.hk/~xgwang/CUHK_identification.html>`_), you need to enable ``use_metric_cuhk03`` in ``ImageDataManager`` to activate the *single-gallery-shot* metric for fair comparison with some methods that adopt the old splits (*do not need to report mAP*). In addition, we support both *labeled* and *detected* modes. The default mode loads *detected* images. Enable ``cuhk03_labeled`` in ``ImageDataManager`` if you wanna train and test on *labeled* images.

.. note::
    The code will extract images in "cuhk-03.mat" and save them under "cuhk03/images_detected" and "cuhk03/images_labeled". Also, four json files will be automatically generated, i.e. "splits_classic_detected.json", "splits_classic_labeled.json", "splits_new_detected.json" and "splits_new_labeled.json". If the parent path of ``$REID`` is changed, these json files should be manually deleted. The code can automatically generate new json files to match the new path.
    

MSMT17 (``msmt17``)
^^^^^^^^^^^^^^^^^^^^^
- Create a directory called "msmt17" under ``$REID``.
- Request the dataset as described at https://www.pkuvmc.com/dataset.html (a signed release agreement, sent by e-mail), then extract the files to "msmt17".
- The data structure should look like

.. code-block:: none
    
    msmt17/
        MSMT17_V1/ # or MSMT17_V2
            train/
            test/
            list_train.txt
            list_query.txt
            list_gallery.txt
            list_val.txt

VIPeR :math:`^\dagger` (``viper``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
- The download link is http://users.soe.ucsc.edu/~manduchi/VIPeR.v1.0.zip. It redirects to HTTPS with a certificate that could not be verified, so the automatic download fails and we could not check that the file is still there.
- Organize the dataset in a folder named "viper" as follows

.. code-block:: none
    
    viper/
        VIPeR/
            cam_a/
            cam_b/

GRID :math:`^\dagger` (``grid``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
- The download link is http://personal.ie.cuhk.edu.hk/~ccloy/files/datasets/underground_reid.zip.
- Organize the dataset in a folder named "grid" as follows

.. code-block:: none
    
    grid/
        underground_reid/
            probe/
            gallery/
            ...

CUHK01 (``cuhk01``)
^^^^^^^^^^^^^^^^^^^^^^^^
- Create a folder named "cuhk01" under ``$REID``.
- Download "CUHK01.zip" from http://www.ee.cuhk.edu.hk/~xgwang/CUHK_identification.html and place it under "cuhk01/".
- The code can automatically extract the files, or you can do it yourself.
- The data structure should look like

.. code-block:: none
    
    cuhk01/
        campus/

SenseReID (``sensereid``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^
- Create "sensereid" under ``$REID``.
- Download the dataset from this `link <https://drive.google.com/file/d/0B56OfSrVI8hubVJLTzkwV2VaOWM/view>`_ (needs a Google account) and extract it to "sensereid".
- Organize the data to be like

.. code-block:: none

    sensereid/
        SenseReID/
            test_probe/
            test_gallery/

QMUL-iLIDS :math:`^\dagger` (``ilids``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
- Create a folder named "ilids" under ``$REID``.
- The original file ("i-LIDS_Pedestrian.tgz" from Queen Mary University of London) is no longer online, and we know of no official replacement. Organize your copy to look like

.. code-block:: none
    
    ilids/
        i-LIDS_Pedestrian/
            Persons/

PRID (``prid``)
^^^^^^^^^^^^^^^^^^^
- Create a directory named "prid2011" under ``$REID``.
- Download the dataset from https://www.tugraz.at/institute/icg/research/team-bischof/learning-recognition-surveillance/downloads/prid11 and extract it under "prid2011".
- The data structure should end up with

.. code-block:: none

    prid2011/
        prid_2011/
            single_shot/
            multi_shot/

CUHK02 (``cuhk02``)
^^^^^^^^^^^^^^^^^^^^^
- Create a folder named "cuhk02" under ``$REID``.
- Download the data from http://www.ee.cuhk.edu.hk/~xgwang/CUHK_identification.html and put it under "cuhk02/".
- Extract the file so the data structure looks like

.. code-block:: none
    
    cuhk02/
        Dataset/
            P1/
            P2/
            P3/
            P4/
            P5/

CUHKSYSU (``cuhksysu``)
^^^^^^^^^^^^^^^^^^^^^^^^^^
- Create a folder named "cuhksysu" under ``$REID``.
- Download the data to "cuhksysu/" from this `google drive link <https://drive.google.com/file/d/1XmiNVrfK2ZmI0ZZ2HHT80HHbDrnE4l3W/view?usp=sharing>`_.
- Extract the zip file under "cuhksysu/".
- The data structure should look like

.. code-block:: none
    
    cuhksysu/
        cropped_images

University-1652 :math:`^\dagger` (``university1652``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
- A geo-localization dataset of buildings, see https://github.com/layumi/University1652-Baseline.
- The automatic download saves "University-Release.zip" (8.6 GB) in "university1652/" and extracts it there. It starts whenever "university1652/University-Release/" is missing.
- For the manual setup, create a folder named "university1652" under ``$REID`` and extract "University-Release.zip" there.
- The data structure should look like

.. code-block:: none

    university1652/
        University-Release/
            train/
            test/
                query_drone/
                gallery_satellite/

VeRi-CARLA (``veri_carla``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
- A synthetic vehicle dataset. Download it from the link at https://github.com/sekilab/VehicleReIdentificationDataset.
- Unlike the other datasets, it has no folder of its own: the image folders must sit directly under ``$REID``.
- The data structure should look like

.. code-block:: none

    $REID/
        image_train/
        image_query/
        image_gallery/
