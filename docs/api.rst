API Reference
=============

All public functions are accessible via the ``iterative_scANVI.mapping``
module (or its top-level re-export ``iterative_scANVI``).

.. code-block:: python

   import iterative_scANVI.mapping as isc_mapping


Primary entry point
-------------------

.. autofunction:: iterative_scANVI.mapping.iteratively_map


Gene selection
--------------

.. autofunction:: iterative_scANVI.mapping.get_model_genes


Model training and inference
----------------------------

.. autofunction:: iterative_scANVI.mapping.run_scVI

.. autofunction:: iterative_scANVI.mapping.run_scANVI

.. autofunction:: iterative_scANVI.mapping.query_scANVI


Utilities
---------

.. autofunction:: iterative_scANVI.mapping.save_anndata

.. autofunction:: iterative_scANVI.mapping.get_model_names
