a = [1,9,12,20,23,34]

buton={'b1':1,
'b2':7,
'b3':13,
'b4':19,
'b5':25,
'b6':31}

sig = ''
while(sig==''):
    for bn in buton.keys():
        if buton[bn] in a:
            print(bn)
            break
    
    buton = {k: 36 if v - 1 == 0 else v - 1 for k, v in buton.items()}
    sig=input()
