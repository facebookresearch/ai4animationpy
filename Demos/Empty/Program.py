# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

from ai4animation import AI4Animation


class Program:
    def __init__(self, variable):
        self.Variable = variable

    def Start(self):
        # Initialize things here
        print(self.Variable)

    def Update(self):
        # Update things here
        return

    def Draw(self):
        # Draw things here
        return

    def GUI(self):
        # GUI things here
        return


def main():
    AI4Animation(Program("Hello World"))


if __name__ == "__main__":
    AI4Animation.ArgumentParser().parse_args()
    main()
