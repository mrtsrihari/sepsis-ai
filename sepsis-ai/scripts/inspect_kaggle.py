import kagglehub
print('kagglehub members:')
print([m for m in dir(kagglehub) if not m.startswith('_')])

try:
    import kagglehub.datasets as ds
    print('\nkagglehub.datasets members:')
    print([m for m in dir(ds) if not m.startswith('_')])
except Exception as e:
    print('could not import kagglehub.datasets:', e)

try:
    import kagglehub.pandas_datasets as pd_ds
    print('\nkagglehub.pandas_datasets members:')
    print([m for m in dir(pd_ds) if not m.startswith('_')])
except Exception as e:
    print('could not import kagglehub.pandas_datasets:', e)
