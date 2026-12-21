from draw import *
# Narrowing resolvent tests, with a denser tail comparison on R=1, 1.5 and 2.
focus={'10':(1,[12]),'15':(1.5,[12,18]),'20':(2,[16,24]),'25':(2.5,[20]),'30':(3,[24])}
def gen(tag):
 r,ls=focus[tag[1:]]
 states=[state(r,l) for l in ls]
 out=tmp/tag
 dest=base/'runs'/tag
 dest.mkdir(exist_ok=True)
 sg.generate(states,out,(11890000 if tag[0]=='p' else 13890000)+int(tag[1:]),2048 if tag[0]=='p' else 4096,384)
 for f in ('receipt.json','MANIFEST.json','progress.json'):shutil.copyfile(out/f,dest/f)
if __name__=='__main__':
 for tag in sys.argv[1:]:gen(tag)
