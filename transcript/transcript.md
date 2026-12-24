# Transcript

The narration of *The Machine That Dreams*, chapter by chapter, with the start time of each chapter in the film.
Subtitles: [`the_machine_that_dreams_en.srt`](the_machine_that_dreams_en.srt).

## 0:00 The prediction game

A robot pushes a glass across the table, a bit too close to the edge.

The glass starts to tip. And you already know how this ends. Nobody ever taught you the equations of a falling glass. You've just seen a lot of glasses.

Now, on the same table, a ball rolls behind a panel. For a second, you can't see it anymore. But you still know roughly when it's going to come out, and roughly where.

And then there's this robot arm. It's about to pick up a carton, and it thinks the carton is full. It's empty. So the arm flies up, because it had already decided how hard to pull, before it even touched the carton.

What things do. What things do when you can't see them. And what you do yourself.

You can predict all of that without calculating anything. It's as if there were a copy of the world running in your head, slightly ahead of the real one.

Now let's show the same scenes to a machine. Nobody taught this one any physics. It watched an enormous amount of video, and learned to predict what comes next. We give it the first few frames, and a short description of the scene.

Here is the ball again. And here is what the machine thinks happens next. It comes out. On time, and in the right place. We ran it four times. Four times out of four.

Now the glass. It tips over, and ends up lying on its side, right on the edge. And there it stays. Nothing falls. Not the glass, not the milk. So the glass, which looked like the easy one, it got wrong. Both times. So it carries a model of the world too. Partly. And nobody wrote that one in either.

Which is the question of this film. Can you understand the world just by learning to predict it?

By the end of this film, we will watch a rat dream the route it ran that afternoon. We will watch a machine raised entirely inside its own dream, and then dropped into the real game. We will open a world that a machine built for itself, and read what it decided to keep. And we will find the one thing that every single one of these machines is missing. But that question was first written down in nineteen forty-three, by somebody who did not live to see any of it.

## 2:50 I.1 The small-scale model

In nineteen forty-three, a psychologist in Cambridge, Kenneth Craik, published a small book called The Nature of Explanation. Two years later he died in a road accident, at thirty-one. In that book there is one sentence. It is the ancestor of everything in this film.

"If the organism carries a small-scale model of external reality and of its own possible actions within its head, it is able to try out various alternatives, conclude which is the best of them, react to future situations before they arise." Let's take that sentence slowly. He says a small-scale model. So it's not a copy of the world, it's something smaller that works the same way. He says it covers the organism's own possible actions. So the model isn't only about the world out there, it's also about what you can do to it. And he says before they arise, because the whole point is to deal with the future.

Craik had a picture for this, and it was not a brain. It was a shipyard. You do not build an ocean liner and wait to see whether it sinks. In his words: the Queen Mary is designed with the aid of a model in a tank, because of the greater cheapness and convenience of the latter. A model earns its place because it is cheaper than reality.

So: a small thing, inside you, that runs the world forward cheaply, so that you can be wrong in your head instead of being wrong in the world. That's the idea. So, can a machine build one of those by itself? And if it can, what's inside it?

## 4:40 I.2 Why you cannot tickle yourself

Before we get to machines, there's an experiment worth looking at, because what Craik wrote was only a hypothesis, and you can test part of it on yourself. Try this, now. Tickle the palm of your own hand. Now picture somebody else doing exactly the same thing to you. It is not the same. It is not even close. Nothing about your skin has changed. Same pressure, same speed, same hand.

In the late nineteen nineties, three researchers in London built a machine to measure that. A robot arm brushed the palm of the right hand. In one condition, you drove the arm yourself, with your other hand. In the other condition, the robot moved on its own. On the skin, the two were identical. People rated the touch they had produced themselves as clearly less ticklish.

Here is the explanation, and it is Craik's sentence in miniature. When your brain sends a command to your hand, it keeps a copy of that command. From the copy, it predicts what the hand is about to feel. And then it subtracts that prediction from what actually arrives. So what reaches you is not the touch. It is the part of the touch that was not predicted.

And then the elegant part. In the same experiment, they slipped a small delay between the movement of your hand and the touch on your palm. A fifth of a second. The tickle comes back. And of the sixteen people they tested, fourteen never noticed the delay. Think about what that means. It is not that your brain ignores your own hand. It is that your brain had the right answer, at the right time, and cancelled it. Change the timing, and the prediction no longer lines up.

That is a world model. A small one, about your own arm, running very slightly ahead of reality. You have had it all your life. You never notice it until you try to tickle yourself. Now let us build one.

## 6:48 I.3 The same trick, pointed at a world

If you have seen the first film in this series, you have already met this trick, in a different costume. A language model is trained to predict the next word. That is the whole of its job. Now take the same trick, and point it at a world instead of at a text.

Here's a tiny world. It's sixteen pixels across, with a bright square somewhere in it, and four buttons. That's all there is. We give the machine one thing for free. It can see where the square is. What it has no idea about is what the buttons do.

So it keeps a table, with one row for each button. Each row is a guess about how far the square will move if you press that button. The table starts at zero, so every row says the same thing: nothing will happen.

Then it goes round in a loop. It presses a button, predicts where the square will be, looks at where it actually is, and moves its guess halfway towards what happened.

Watch the first three presses of one button. The first prediction is wrong by a whole pixel. The second, by half a pixel. The third, by a quarter. That is all the learning there is here. Be wrong, and halve it.

After a handful of presses, the table is almost right. One button means plus one across. Another means minus one. The other two, the same thing, vertically. Nobody wrote that in. There is no line anywhere in this program that says which button is which. The world said it, by being predicted badly.

And now that table is worth something. We give the machine three targets, one at a time. At every step it asks its own table a single question: of these four buttons, which one brings the square closer? It reaches all three. Thirty-six steps. The best possible route would have been thirty-four.

Those two extra steps are not noise, and they are worth a sentence. At step eleven, it pressed a button it had never pressed before, and went the wrong way. It spent two steps finding out what that button does.

Now take the table away. Same world, same three targets, same budget of steps, and buttons pressed at random. It does not reach a single one of the three. Two wasted steps, against never arriving at all. That is what a world model is worth, in the smallest world we could build.

## 9:25 I.4 When the world cheats

Now let's make the world slightly bigger. There are two rooms, with a wall between them, and a gap in the wall. And this time, we do not hand the machine the position. It only gets the images, and one job: predict the next one. How it describes what it sees is its own business. That is the whole of the next act.

Two hundred runs through this world. At the tenth image, we cheat. We break one of the rules of the world, and we watch the gap between what the model predicted and what actually arrived.

Normally, that gap is almost nothing. Now teleport the point. One pixel away from where it should have been, and the error jumps to fourteen times its normal level. Three pixels, which is further than this point can travel in one step: a hundred times. Eight pixels: three hundred and forty-seven.

And then it stops. Twelve pixels does not surprise it more than eight. Past a certain point, impossible is simply impossible, and this model has no way of telling you how impossible.

And there is nothing in this model that was built to detect anything. No alarm, no threshold, no line of code that says that cannot happen. The surprise is just the prediction being wrong, loudly. You have the same thing. It is why a hand on your shoulder makes you jump, and your own hand does not.

But be careful about what that is worth. The error tells the model that something was wrong. It does not tell it what. Not which rule broke, not where, not whether it will break again. A flinch is not a diagnosis. Hold on to that one. It comes back in the last minutes of this film.

Because here is where we are. A machine can learn a world well enough to be shocked by it. So what does it actually contain? What does a machine keep, when it learns a world?

## 11:30 II.1 The map nobody needed

Before we open that machine up, we need to talk about rats. In nineteen forty-eight, an American psychologist called Edward Tolman published a paper with a title that was, at the time, close to an insult: Cognitive maps in rats and men. The orthodoxy he was arguing with was simple and strong. A rat learns a maze because the turns that led to food were rewarded, and rewarded turns get stronger. Stimulus, response, reward. Nothing in the middle. Nothing you would call knowledge.

Tolman's first piece of evidence was not his own. It was an experiment by Hugh Blodgett, from nineteen twenty-nine. Three groups of rats ran the same maze. One group found food at the end, every day, as usual. The other two found nothing, one group for two days, the other for six. They were simply picked up, and fed in their cages two hours later. Those rats wandered the maze for days, for no reward at all. Their error curves barely moved. And then, on day seven, the food appeared.

In Tolman's words: their error curves did drop astoundingly. Overnight, the unrewarded rats were nearly as good as the rats that had been paid from the first day. They had learned the maze. They had simply had no reason to show it.

But the cleanest version of the idea is in the same paper, and it is almost absurd. A Y shaped maze. Water in one arm, food in the other. And during the whole of training, the rats are neither hungry nor thirsty. They have no reason to care about either arm. They just walk around. Later, the same rats are made hungry, and put back in. They go straight to the food side.

Nothing was reinforced, because nothing was wanted. And yet the knowledge was there, waiting for a reason to be used. Tolman's own words for what the rat had built are careful, and worth keeping: a tentative, cognitive-like map of the environment. Not a habit. A map.

## 13:51 II.2 Cells for places

Twenty-three years later, in London, two researchers found that map. They were looking for memories. John O'Keefe and Jonathan Dostrovsky lowered fine electrodes into the hippocampus of rats, and let the animals walk around a small platform. They listened to single cells, one at a time.

Most of what they found had nothing to do with places. But here and there, they found a cell that did something strange. It fired when the rat was in one particular part of the platform, and went quiet everywhere else. Move the rat, and the cell went silent. Bring it back, and the cell started again. Today, from a few dozen of these cells, you can read off where an animal is standing.

So the map is not a figure of speech. It has a place in the brain, and cells that answer for places. Now. We have a machine that learned a world. Does it have anything like that?

## 14:51 II.3 It knows where the wall is

Back to the two rooms, the wall, and the gap in the wall. Remember what this model was trained to do, and it was only ever one thing: predict the next image. Nobody ever told it that there is a wall.

So we set a trap. We bring the point up to the wall, and then we make one of three things happen. It stops. Or it carries on, straight into the wall. Or it teleports six pixels, to the other side. And we run exactly the same three endings in three places: against the wall, at the edge of the doorway, and in the middle of the doorway.

Against the wall, stopping surprises it a little. Walking into the wall surprises it about ten times more. In the doorway, it is the exact opposite. Walking through is unremarkable. Stopping surprises it about eighteen times more.

Read that again, because it is the whole point of this act. This model is not surprised by walls in general. At the wall, it expects a stop. In the gap, it expects a crossing. It knows where the hole is.

One honest detail, and it sharpens the claim rather than weakening it. The teleport through the wall shocks it. But the same teleport through the open doorway shocks it almost as much. Of course it does. A point that moves six pixels in one step is impossible on either side. It is not shocked by walls. It is shocked by whatever its own prediction did not allow. And what its prediction allows, here, has the shape of this room. So there is something in there with the shape of the world. Let us look at it.

## 16:41 II.4 Probing eight numbers

Here's what this model turns an image into. Eight numbers. It's not a smaller picture, and it's not a sketch. It's just eight numbers, and the next image is predicted from them. You cannot look at eight numbers and see a room. So we do what researchers do with a model they cannot read. We probe.

A probe is a small read-out, trained on top of the model, with the model frozen. You ask it to recover something about the world from those eight numbers. Where is the point? Which room is it in? Is it in the doorway? How bright is the scene? If the read-out succeeds, the information was in there.

And before any of that, the discipline, which matters more than the result. Run the same probe on the raw pixels. All five hundred and seventy-six of them, with no model at all. The pixels win every single one. The position, almost perfectly. Which room, the doorway, the brightness: essentially perfectly. Of course they do. The point is a bright spot on a fixed background, and a weighted sum of pixels is a perfectly good spotlight.

So write this down, because it is the rule that makes the rest of this film trustworthy. A probe that succeeds on your clever representation proves nothing, until you have run it on the dumbest representation you have.

Now, the eight numbers. Read them in a straight line, which is the simplest thing a read-out can do: a weighted sum, and nothing else. It gets the vertical position roughly right, and the horizontal position badly wrong. Then ask the same question differently. Take the ten training images whose eight numbers are closest to these, and average their positions. That recovers where the point is almost exactly. So the position is in there. It is simply not written along straight lines.

And you can see why. Take each of the eight numbers, and colour the whole room by its value. You do not get eight ramps, rising from left to right. You get slow waves. One or two hills, one or two valleys, several pixels wide, changing gently as the point moves. You cannot build a ramp by adding up hills and valleys. That is the whole reason the straight-line read fails. Not an absence of knowledge. A shape of knowledge.

## 19:13 II.5 What training changed

Which brings the result we did not expect. Take the same network before any training at all. Weights drawn at random. It has never seen this world, it has never predicted anything. Probe it with the nearest neighbours. The position is already there, almost perfectly. A network full of random numbers already keeps track of where the point is. Of course it does: it is a stack of small filters, and a bright spot survives them.

So what did the training actually buy? The straight-line reads of where the point is all got better. But the thing that matters for the rest of the film is something else.

Ask: how far apart do two positions have to be before their representations are as different as two positions picked at random? Call that becoming strangers. In the raw pixels, two positions become strangers at two to three pixels apart. The spot is about one pixel wide, so once it has moved two or three pixels, the two images have nothing left in common. The untrained network inherits exactly that. The trained model does not become a stranger to itself until about five pixels. At three or four pixels apart, where the two images share almost no pixel at all, its eight numbers are still clearly close together.

Training widened what nearby means. We think we know why, though we cannot prove it: the point never moves more than about two pixels at a time, and its next position is easier to predict if the numbers change smoothly from one step to the next.

And now the limit. Beyond six pixels, that curve goes flat. Two positions ten pixels apart and two positions twenty pixels apart look just as different as two positions picked at random. Close up, this space is a map. Far away, it is a fog.

## 21:17 II.6 The model that predicts nothing is never wrong

One last thing about this act, and it is the kind of thing that only shows up when you build the thing yourself. Everything here runs on one loop: turn the image into numbers, predict the next numbers, compare with what actually happened, and reduce the gap. But notice what is being trained. Not just the prediction. The numbers themselves. Which means there is a free way to win.

Make every image give the same eight numbers. Then the prediction is always right. The gap is always zero. The error falls to almost nothing, and it stays there. And the map is gone.

We ran it, in the same two rooms. The error collapses. And the eight numbers almost stop moving. From image to image, they vary nearly four hundred times less than in the model we have been reading. A model that predicts nothing is never wrong.

And this is not a cosmetic problem, which is what we assumed before measuring it. Probe the collapsed model and the information is not just shrunk. Most of it is gone. The nearest neighbours find the position a third as well as before. Which room, and the doorway, fall to chance.

With one exception, and it is a beautiful one. One thing holds up better than all the rest. The brightness. Think about why. The brightness never changes during a run. So it costs the prediction nothing to keep it. The position changes every time the agent presses something, so predicting it is work. A collapsed model keeps best what it never had to predict.

So a model like this needs a guard: something that keeps those numbers spread out, whether the prediction wants it or not. There is a small industry of such guards, and we do not need their names here. What matters is this: without one, the whole thing quietly destroys its own map while its error report says everything is fine.

So, what does a machine keep when it learns a world? It doesn't keep a picture, or a list of places. It keeps eight numbers, and together they form a space. The model had to learn what nearby means in that space. It holds the shape of the room, it goes blank beyond a few pixels, and the model would have thrown it all away if nobody had stopped it. A map you can read. Now let us use it.

## 23:53 III.1 The rat that hesitates

Go back to Tolman's paper for a moment, because there is a second thing in it, and it is the reason this act exists. Tolman noticed that at a fork in a maze, a rat often does something that a stimulus and a response cannot explain. It stops. It looks down one arm. Then down the other. Sometimes it leans into one, backs out, and leans into the other. And then it chooses.

The behaviourists of the nineteen thirties had a name for this, and the name gives the whole game away. They called it vicarious trial and error. Trial and error, but vicarious. Not in the world. Somewhere else. Which is almost exactly Craik's sentence from the first act. Try out various alternatives, conclude which is the best of them, react to future situations before they arise.

Fifty-nine years after Tolman's paper, two researchers in Minnesota put electrodes in that map, and watched what it does during that pause. Adam Johnson and David Redish recorded enough place cells at once to decode, moment by moment, the position the hippocampus was representing. Not where the rat was. What the map was saying.

At the fork, while the animal stands still, the decoded position leaves the animal. It sweeps forward, down one arm. Then it comes back, and sweeps down the other. Forward, by preference, and not backward.

The rat is standing at a fork, and its map is going down both arms without it. Craik wrote that sentence as a hypothesis about what a brain would have to do. There it is, in a rat.

So: a map is good for knowing where you are. But a map you can run forward is good for something else entirely. It lets you be wrong somewhere that does not cost anything. Our machine has a map. Can it do that?

## 26:07 III.2 A thousand plans before moving

Here is the job. The point starts somewhere. A target appears somewhere else, often in the other room. The machine has forty steps to get within a pixel and a half of it. It has no map of the rooms, no path finder, no instruction about walls. It has the eight numbers, and the one thing it learned by predicting: what its own actions do to those numbers.

So it does the only thing it can do. It makes things up. It invents a hundred plans at random. Each plan is ten moves long. It imagines all hundred of them, in its own head, without moving: for each plan, it runs its own prediction ten steps forward and asks how close that lands to the target. Then it keeps the ten best, draws a hundred new plans around those ten, and does it again, ten times over.

In total, that's ten thousand imagined steps, and a thousand plans to rank. And it takes less than a second, on one processor core.

Watch it narrow. In the first round, the best of the hundred plans gets reasonably close, and the average of the ten best is three times worse. By the tenth round, the plans have stopped disagreeing with each other, and the best one lands, in imagination, almost exactly on the target.

Then it executes that plan for real. The point goes through the doorway, and stops four tenths of a pixel from the target. It has never been told where the doorway is. It worked out, in its own imagination, that going through the gap is the way to get the two sets of numbers to agree.

That is the rat at the fork, with a bigger budget.

## 28:15 III.3 Imagining is not the hard part

Now the honest version, which is a hundred episodes instead of one well chosen example. Targets scattered anywhere, usually in the other room, typically fifteen pixels away.

Press buttons at random, and you reach the target seven times out of a hundred. With the learned model doing the imagining: thirty-one. Four and a half times better than chance. And still sixty-nine failures.

So we sorted the hundred episodes by how far away the target was. And the failure has a shape. When the target was less than six pixels away: eleven out of eleven. Perfect. Six to twelve pixels: seventeen out of twenty-four. Twelve pixels or more, which is most of them: three out of sixty-five.

You already know why. Act two measured it. Under about five pixels, this space is a map. Beyond that, the distance between two positions stops meaning anything: twelve pixels away and twenty pixels away look equally far, which is to say, as far as two points picked at random. The planner can see the target exactly as far as the map is a map. Beyond that, it is choosing between a hundred plans that all look equally hopeless.

And now the measurement that changes the lesson. We took the imagination away, and gave the planner the real world as its simulator. A perfect model. No prediction error at all. Same objective, same budget, same hundred episodes. Thirty-three out of a hundred, instead of thirty-one. At long range, the two score exactly the same: three out of sixty-five. So the dream was never the bottleneck. A flawless simulator, pointed at the same goal, with the same way of measuring progress, fails in the same places.

Change one thing. Keep the perfect simulator, and stop measuring progress in the model's own space. Measure it as the distance to the target in the room, in a straight line: eighty-seven out of a hundred. Measure it as the distance along a path that goes round the wall: a hundred out of a hundred.

Imagining is not the hard part. Knowing what to aim for is.

One more limit, and then the good news. We measured how fast the imagination goes wrong on its own terms. Over fifteen imagined steps, the point it imagines drifts from two tenths of a pixel to almost a whole pixel. So a dream of ten steps is useful. A dream of a hundred would not be. And the people building the big systems are all trying to buy the same thing: more steps before the dream rots.

## 31:12 III.4 The rat that dreams

Which brings us to the most remarkable thing in this film, and it was measured in nineteen ninety-four, in three rats. Matthew Wilson and Bruce McNaughton recorded place cells while a rat explored, and then while the same rat slept. And they compared the sleep after the run with the sleep before it.

Cells whose places overlapped, so cells that had fired together while the animal was walking, fired together again during the sleep that followed. More than they had during the sleep before. Cells that had been idle, or whose places were nowhere near each other, did nothing of the sort. Something about the walk was being re-expressed in a sleeping brain.

Seven years later, in the same laboratory, Kenway Louie and Matthew Wilson found the rest of it. In rapid eye movement sleep, it is not only that the cells come back together. The whole sequence comes back. In the right order. And this is the part that is hard to read calmly: at the same speed. Tens of seconds, minutes of behaviour, replayed at the speed it happened.

A rat ran a route. Later, while it slept, the map ran it again. Whether that is a dream in the sense that you mean the word is not something a measurement can settle, and this film will not pretend otherwise. What is measured is the replay.

And there is a last piece of evidence, from people, and it closes the circle of this act. In two thousand and seven, a group in London worked with five patients whose hippocampus, that same structure, was damaged on both sides. These patients cannot form new memories. That was already known. The question was different. They were asked to imagine something that had never happened. Lying on a beach. Standing in a museum. Four of the five could not do it. Not because they refused, and not because they could not speak. They produced fragments, like grains of sand, or a ship's horn. They had the pieces, with no scene to hold them.

If the London group is right, the organ that holds the map of where you have been is also the organ that builds the places you have never been. Damage it, and you lose the past and the future in the same stroke.

Now let's put all of that together. The map sweeps forward when there's a choice to make. It runs the day again at night. And when it's damaged, imagination seems to go with it. That is not a filing cabinet. That is a simulator.

## 34:00 III.5 The machine that dreams

In two thousand and eighteen, David Ha and Jürgen Schmidhuber published a paper called World Models. It is the reason this film has the title it has. They did it in two steps, and the order matters.

First, the car. A model watched a racing game, learned to predict what came next, and could then generate the game itself. On the right of your screen is not the game. It is the model's own continuation of it. The driver that was trained in the real game can be dropped into that hallucination, and it drives.

Then the second experiment, which is the one that matters. A different game: dodge the incoming fire. This time they did not train the agent in the game at all. They trained it inside the dream. The agent spent its entire education in a world generated by its own model, a world that does not exist, built out of its own predictions. And then they put it in the real game. It played it well. Well enough to count as solving it.

And one thing went wrong in a way that is worth more than if it had gone right. Left alone in a dream it could influence, the agent found the dream's weak spot. It discovered a way of behaving that its own model could not simulate properly, a corner of its imagination where the danger simply stopped happening. And it went and lived there. It had not learned to survive. It had learned to break its own dream. The fix was to make the dream less predictable on purpose, by adding noise to it, so that its flaws became much harder to exploit. A machine that cheats in its own imagination, and the cure is uncertainty. Remember that agent. It comes back at the very end.

None of which was new as an idea. In nineteen ninety-one, Richard Sutton had written the recipe down: an agent that learns from real experience, and then goes on learning from experience it generates itself, between actions. He called it Dyna. Three years later, three sleeping rats gave it a biological cousin.

What has happened since is scale. A line of systems called Dreamer practises its behaviour in imagination, inside its own model. One of them was the first to find diamonds in Minecraft without a single human example. The most recent one got there from recordings of people playing, without ever touching the game itself.

And another system, called MuZero, plans inside its own model without ever predicting a picture of the future. Which is a hint, and it is the question of the last act.

Everything we have seen imagines in a space the machine invented for itself. Eight numbers in our case, a few thousand in the real systems. And that space has one glaring inconvenience. You cannot watch it. A dream you can actually look at would be worth something. It would be checkable. It would be shareable. You could drive in it. Half of this field thinks that is the whole point. And the other half thinks it is a trap.

## 37:21 IV.1 The school of rendering

There is another way to build a world model, and in the last two years it has produced the most spectacular things in this field. Do not compress the world into eight numbers, or into eight thousand. Predict the picture. All of it. Every frame.

As of two thousand and twenty-six, systems of this kind generate worlds you can walk around in. You give a sentence, you get a place. You press forward, and the next frame arrives. You turn around, and in the good cases, what was behind you is still roughly there. No map of that world was ever built. There is no room in memory with a wall and a door in it. Every frame is predicted, from the frames before it and from what you just did.

And the appeal is obvious, which is why the money is there. A world you can watch is a world you can check. You can show it to someone. You can drive in it. You can generate a situation your robot has never met, as many times as you like, and train on it.

Render everything. The world as video. So why would anybody do anything else?

## 38:37 IV.2 The ruler that measures the wallpaper

Because of a measurement we can do in the smallest world we have, and which is easier to feel than to argue about. Take these three pictures. The first one is a square on a noisy background. In the second one, the square hasn't moved at all, but we've redrawn the background. In the third one, the background is the same, and the square has moved by one pixel. Which of the two is more different from the first?

Measure it the obvious way. Subtract the pictures, square the differences, take the average. It is the standard way to say how far one picture is from another. The picture where the state of the world changed is three times closer than the picture where nothing happened at all. In pixels, redrawing the wallpaper counts for more than moving the thing that matters.

And it gets worse. Move the square further and further, and the distance in pixels stops growing after three pixels. Beyond that, the two squares no longer overlap, and a shift of ten pixels looks exactly like a shift of three.

Think about what that does to everything in the last act. A machine that imagines a thousand plans has to score them. If it scores them in pixels, then past three pixels it cannot tell whether it is getting closer. The plan that nearly arrives and the plan that goes nowhere come back with the same number. The pixel distance mostly measures the noise. Not the state.

So what does a space the machine learned by itself do? The second act measured it. Two positions become strangers at two or three pixels apart in the raw pixels, and only at about five in the space the model built. Beyond six, it is flat. So: better than the pixels. By a factor of about two. And past six pixels, just as blind. That is the state of this argument, in a world with one point and one wall. Both sides of the schism are arguing about how to fix that.

## 40:45 IV.3 The school of abstraction

The other school starts from that, and states it as a principle. In two thousand and twenty-two, Yann LeCun wrote a long proposal for how to build a machine that understands the world, and its central claim is a refusal. Do not predict the pixels. You cannot, and you should not want to.

Here is the argument, and it is a good one. Watch a branch in the wind. You know, roughly, what the branch is about to do. You have no idea what each individual leaf is about to do, and nothing in the universe does, and it does not matter. A model that insists on predicting every pixel of that scene spends almost all of its effort on the leaves. It is not just wasteful. It can be the whole job.

So predict in the space of representations instead. Encode what you see. Encode what comes next. And train the model to predict the second encoding from the first, plus the action. Never draw a picture at all. That is the family our small model belongs to. It is also the family of published systems that watched more than a million hours of video, and that now move real robot arms, in labs they had never seen.

And you have already seen the price, which is why this film spent an act on it. You cannot watch it, only probe it, and what a probe reads depends on how you ask. It can collapse, because a model free to invent its own space is free to invent one where nothing ever happens. And the space it does build is good near, and fog far.

So there are two schools. The first one renders everything. You can watch what it does, but it has to be scored on pictures. The second one works with abstractions. You can't watch it, and it has to be guarded against its own laziness. Nobody has settled this. As of two thousand and twenty-six, both sides are producing results that embarrass the other, and the honest summary of the disagreement is that it is a bet about where the uncertainty of the world should be allowed to live. In the picture, or in the description.

## 43:02 IV.4 The rendering is not the understanding

The first film in this series was about a machine that can tell you how sure it is. What it says and the signal inside it turned out to be two different things. One line summed it up. The verbal report is not the measurement.

Here is the same sentence, for worlds. The rendering is not the understanding. A model can paint you a flawless picture of the next second and have understood nothing about it. And a model can understand that the branch will bend without being able to show you a single leaf. Which does not tell you which school is right. It tells you that looking convincing is not evidence, in either direction. And that is a thing worth carrying out of this film.

## 43:48 IV.5 What both of them get wrong

Which brings us back to a ball. In the first minutes of this film, we rolled a ball behind a screen, and you knew, without doing anything, which side it would come out. We gave the same few frames to a model that generates video. And the ball came out, every time.

Then we made it easier. We told it the answer: one sentence added to the request, describing exactly what happens. The ball rolls behind the panel, and comes out on the other side. Both times, the ball never came out. Once, it reappeared on the front of the panel, and stayed there. Once, it reappeared in front of the panel, at its foot, and stayed there. The words went into the picture. The physics did not.

Then we took the panel away. An empty table, nothing in the way, the same ball. We ran it twice. Once, the ball slowed down, stopped halfway across the table, and rolled back the way it came. Then forward again. Nothing had touched it. The other time, it rolled to the very end of the table. And stopped there. It did not fall. Like the glass. In all these videos, we never once saw anything fall.

And this is not an impression from watching a few clips. There are published tests for exactly this. Short scenes, in pairs. One possible, one impossible. Is the model more surprised by the impossible one? On the first of these tests, a model of our family scored ninety-eight percent. In the same study, a pixel predictor and two large chat models stayed near chance. So the test was made harder. On the new version, people score ninety-six percent. The best world models tested, from both schools, stayed under sixty. Fifty is a coin toss.

The abstraction school does not get to be smug here. Our own model, probed in the second act, had the shape of a room with a wall in it. Give it something it has never seen and it has no idea. Ask it to plan twelve pixels away and it fails sixty-two times out of sixty-five. On the newest examination, both schools fail. They fail it differently, which is interesting, and they fail it.

## 46:18 IV.6 The bet that you can skip all this

And then there's a third answer, which is that you don't have to build any of this. You take the machine from the first film, the one that predicts the next word, you make it bigger, you feed it more, and a model of the world will grow inside it, by itself.

The argument is not silly. One of the people who built these machines put it in one sentence. A token, in that sentence, is a piece of a word. "Predicting the next token well means that you understand the underlying reality that led to the creation of that token."

And there is evidence. In two thousand and twenty-three, a team trained a small model of this kind on one thing only: lists of moves from a board game called Othello. It never saw a board. Nobody told it the rules. Then they did what we did in the second act. They opened it, and they probed. The board was in there. Square by square. And when they reached in and flipped one square, the model changed its next move. So yes. Predicting a sequence can build a world. Sometimes.

Here is the other experiment. Same kind of model. This one reads routes across Manhattan, millions of them, written as directions. Left. Right. Straight on. It becomes an excellent navigator. Ask it for a route, and nearly every turn it gives is a real turn. Then the researchers drew the map that its answers imply. It is not Manhattan. Streets point in impossible directions. Streets fly over other streets.

And then they forced detours. Change one turn in a hundred, and three routes in ten fail. One turn in ten, and nine in ten fail. Something that really had the map would not lose a single one. Good at the task. Wrong about the world. And you only find out on the day the world changes.

The sharpest objection comes from somebody you have already met. Richard Sutton, the author of Dyna. In two thousand and twenty-five, Sutton was asked about language models. The answer: "They have the ability to predict what a person would say. They don't have the ability to predict what will happen."

The other side replies that every gap of this kind has shrunk as the models grew. But notice what nobody in this quarrel says. Nobody says a machine can do without a model of the world. The quarrel is about where it comes from. Whether it grows by itself, out of enough words. Or whether it has to be learned the way the rat learned it. By moving, and by being wrong. Nobody has settled that one either.

## 49:18 IV.7 Why build one on purpose

So why does anybody still build a world model on purpose? Because there are three things that only a world model gives you.

The first one is training, and you've already watched it happen. A robot that learns in the world breaks things, and takes a day to do a thousand attempts. A robot that learns in a model of the world does a million, overnight, and breaks nothing. Every failure is free.

The second one is anticipation. Acting well is mostly a matter of having run the next two seconds before they happen. That's what Craik was describing, and it's also why your own arm works.

And the third one is data. The situations that matter most are the ones that almost never happen, like a child running into the road. A model of the world can make them happen on demand. Which is also the most dangerous of the three, because a rare event you generated yourself is only as true as your model.

So we have two schools, a third bet, and a lot of things that none of them can do yet. But they all have one thing in common, and this film hasn't mentioned it yet.

## 50:40 Outro: the frozen clock

Every model in this film was trained. And then it stopped. Each of them was fed a world, for minutes or for months, and at some point the training ended, the numbers were saved, and the thing was deployed. From that moment on, it predicts the world as it was on the day its education stopped.

The rat in this film never did that. It ran its route, it slept, it ran it again, and the map kept moving. Nobody ever saved its weights.

And worlds change. A door is bricked up. Another is cut through a wall. A room is repainted. The rule that held every single time for a year stops holding on a Tuesday.

Now, these models are not blind to that. You saw it in the first act. Break a rule of its world and the error jumps, three hundred and forty-seven times the normal level at the worst, and it does it without anybody building an alarm.

But watch what happens next. The surprise passes. And the model goes back to predicting the world as it was. It flinched. It did not learn. It cannot tell you what changed, or where, or whether it will keep changing. And past a certain point, it cannot even tell you how wrong things are. Its surprise has a ceiling. We measured it in the first act.

And remember the agent that found the hole in its own dream. A model that is wrong about its world, and a thing living inside it with no way of knowing. That is not an exotic failure. That is the normal condition of every system in this film, the day after it is deployed.

So. Can you understand the world just by learning to predict it? Partly. A machine can carry a world in its head. We have watched one build it, we have read what it kept, and we have watched it dream. We have also watched it leave a glass lying on the edge of a table. And how would it know when that world has stopped being true?

That is the next film.
