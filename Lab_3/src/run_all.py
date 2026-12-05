import profile_cost
import train
import plot_tradeoffs

if __name__ == "__main__":
    print("== cost profiling ==")
    profile_cost.run()
    print("\n== training ==")
    train.run()
    print("\n== plots ==")
    plot_tradeoffs.run()
    print("\ndone, see ../results/")
