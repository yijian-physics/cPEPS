import features as ft
from features import *
lib=ct.CDLL(str(here/'multi.so'))
lib.multi.argtypes=[ct.c_int]*5+[ct.c_double]*2+[ct.c_void_p]*7
lib.multi.restype=None
