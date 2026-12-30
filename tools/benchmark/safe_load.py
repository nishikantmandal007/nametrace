import gzip, pickle, sys
class Safe(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod == 'builtins' and name in ('dict','list','set','tuple','frozenset'): return getattr(__builtins__, name) if not isinstance(__builtins__, dict) else __builtins__[name]
        if mod == 'collections' and name in ('OrderedDict','defaultdict'):
            import collections; return getattr(collections, name)
        raise pickle.UnpicklingError(f'blocked {mod}.{name}')
def load(p):
    with gzip.open(p) as f: return Safe(f).load()
if __name__ == '__main__':
    d = load(sys.argv[1]); print(type(d), len(d))
    import itertools
    for k,v in itertools.islice(d.items(), 3): print(k, v)
    for k in ['Priya','Sakshi','Venkatesh','Andrea','Nikita','Kim']: print(k, d.get(k))
