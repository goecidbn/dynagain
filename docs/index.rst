dynagain
========

**Dynamic gain analysis for neuronal spike data.**

``dynagain`` is a Python library that computes the frequency-dependent dynamic
gain of neurons from voltage and current recordings.  It implements the full
analysis pipeline -- from spike detection through bootstrap confidence
intervals -- and faithfully reproduces the algorithms of the original Igor Pro
codebase.

.. grid:: 2 2 3 3
   :gutter: 3

   .. grid-item-card:: Introduction
      :link: introduction
      :link-type: doc

      Background on dynamic gain and an overview of the analysis workflow.

   .. grid-item-card:: Getting Started
      :link: getting_started
      :link-type: doc

      Install ``dynagain`` and run your first gain computation in minutes.

   .. grid-item-card:: Details
      :link: details
      :link-type: doc

      Analysis workflow, spike statistics, multi-sweep averaging, and
      bootstrap internals.

   .. grid-item-card:: API Reference
      :link: api/index
      :link-type: doc

      Full documentation for every module, function, and dataclass.

   .. grid-item-card:: Notebook Walkthroughs
      :link: getting_started
      :link-type: doc

      End-to-end examples for single and multi-file ABF workflows and for
      CED Signal ``.cfs`` files.

.. admonition:: Missing a loader for your data?
   :class: tip

   ``dynagain`` currently reads Axon ``.abf`` and CED Signal ``.cfs`` files.
   If your recordings come in a format that is not supported yet, we are happy
   to add a loader:
   `open a loader request <https://github.com/goecidbn/dynagain/issues/new?template=loader_request.yml>`_
   on GitHub or get in touch via the
   `Neurophysics Laboratory <https://www.uni-goettingen.de/en/653379.html>`_
   at the University of Göttingen.  A short example recording helps a lot.

.. toctree::
   :maxdepth: 2
   :caption: Contents
   :hidden:

   introduction
   getting_started
   details
   api/index
   changelog.md
