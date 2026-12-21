TAGS=('s200','s250','s300','s350','s400','t150','t200','t250','t300','t350')
ORDER=('s200','t150','s400','t350','s300','t200','t300','s350','s250','t250')
B=128
PILOT=64
def batches(tag):
    return 512 if tag in ('s400','t300','t350') else 256
def key(tag,r,stage,j):
    return (0x9bb583ca,ord(tag[0]),int(tag[1:]),r,stage,j)
def fields(tag):
    return ['00','01','10','11','20'] if tag[0]=='s' else ['00','01']
def base(tag):
    return .2188 if tag[0]=='t' else (.235 if tag=='s300' else .2188+.147/(int(tag[1:])/100)**2)
