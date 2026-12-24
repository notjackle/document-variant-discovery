"""document_variant_discovery: discover and assign document variants in a scanned-card collection.

Layout:
  paths.py      where data and caches live
  profile.py    CollectionProfile: everything collection-specific (A14)
  profiles/     one module per collection; southborough.py is the first
  data.py       generic loading: card table, thumbnails, full-resolution images
  sheets.py     contact sheets for looking at many cards at once
"""
