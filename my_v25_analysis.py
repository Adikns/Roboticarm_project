import matplotlib.pyplot as plt
with open("adil_train_v2_5_log.txt") as file:
        text = file.read()
        lines = text.split("\n")
        total = len(lines)
        print(total)
        one = lines[0:5]
        for i in one:
            print(i)
        number_loss = []
        for i in lines:
            if "loss:" in i:
                number_loss.append(i)
print(len(number_loss))
print(number_loss[0])

loss = []
steps = []
for i in number_loss:
    split1 = i.split()
    for l in split1:
        if l.startswith("loss:"):
            num = l.split(":")
            bigloss = float(num[1])
            loss.append(bigloss)
        if "/15000" in l:
                num = l.split("/")
                bigstep1 = int((num[0]))
                steps.append(bigstep1)
print(f" First loss:{loss[0]}, last {loss[-1]}, total {len(loss)}" )
print(f" First steps:{steps[0]}, last {steps[-1]}, total {len(steps)}" )
plt.plot(steps, loss)
plt.xlabel("Steps"), plt.ylabel("Losses"), plt.title("Comparison Losses over steps")
plt.savefig("Graph_losses_over_steps")
plt.show()
plt.grid(True)