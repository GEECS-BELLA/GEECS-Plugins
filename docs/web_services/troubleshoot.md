# Troubleshoot

When something is wrong and you do not know why, open Troubleshoot. You pick
from lists and checks run by themselves. If the result is worth keeping, post it
to the operations logbook for whoever looks at it next. The checks only read. The one
thing you can change from here is to restart an IOC.

## Report a problem

1. **What has the problem?** A device, an IOC or service, the scanner, or one
   scan. **Scanner** is for when no scan runs at all; **A scan** is for one that
   failed, was slow, hangs or lacks data.
2. **Which one?** Type a part of its name or its type to narrow the list. A
   device that is off on purpose shows the reason and cannot be reported.
3. **What is wrong with it?** Pick what you see. If none fits, pick
   **I'm not sure**: the same basic checks run either way.
4. For a scan, pick which: the list opens on the last day that has one, the
   running scan included. Pick another day above it. A scan that the Data Portal
   does not list cannot be picked.
5. Check your name and press **Check it**. Nothing is posted yet.

| Subject | You can pick |
|---|---|
| Device | Error or alarm · Frozen or not responding · Won't take a setting · Image looks wrong (cameras) · I'm not sure |
| IOC or service | Down or restarting · Running but not working · I'm not sure |
| Scanner | No scan starts · Stuck · I'm not sure |
| A scan | It failed · It took too long · It is stuck · Data is missing · I'm not sure |

## Read the result

The case's page fills in within seconds, at most half a minute. Each line is
one check:

- **ok**: checked, no fault there.
- **problem**: a fault, in the words of the service that reported it.
- **not checked**: the source did not answer or its answer was too old. It
  says nothing about the device.

For a scan the lines come from what its folder recorded: how it ended and
why, the shots it had to repeat and which device was missing, where its time
went, files that do not fit its shots, and the errors in its log. The case links to the
scan in the Data Portal. While a scan runs, only its progress and its log so
far are known: the table of its shots is written when it ends. A device named as
the last to deliver is not a fault by itself: every shot waits for one.

A LabVIEW device gives little more than whether it is connected. **No fault
found** means these checks found none, not that nothing is wrong.

## Post it to the logbook

Press **Post to the logbook** below the checks, once they are done. Until somebody
does, only the case's own page has the result.

The post is filed under the day of the check, and is in the operations logbook with the tag `#troubleshoot` and the
name of what you picked, so earlier cases of the same device are one tag
away. Edit it to fill in **What fixed it**: that line is what helps the next
person. If the logbook is down, the post waits and is made when it returns; the
case's page says so.

Reporting the same problem again within half an hour opens the case that is
already there.

## Restart the IOC

A case about an IOC, or a device that has one, may offer **Restart** below the
checks. Try it when the device stopped by itself (a cable or network blip, for
one) and the checks show its IOC running without it. You do not need a report:
the Control Room's Systems tab has a **Restart** beside each running service, and
a native device's page has **Restart its IOC**. Both open the same button here.

1. Press **Restart**, read what it stops and what to know first (a stage must
   stand still, for one), check your name and confirm.
2. Wait about a minute. The page says when the IOC is up and whether the fault
   is gone.

It is not offered while a scan is running, for a program that is not an IOC in
service, or within two minutes of the last start; the page says which. Nothing
checks that a stage stands still: that is yours to look at.
**Camera refused** means another session still holds the camera: restart once
more after two minutes, then power-cycle the camera. **No answer** means it may or may not have been restarted: look at the device
before you press again. If the fault is still there after one restart, a second
seldom helps. A scan started within seconds of the press can lose the device. Each restart is posted to the logbook with your name.

## Investigate with Claude

Where the facility has it, a checked case has a second part. Press
**Investigate**: Claude looks at the case, the devices as they are now, the IOC
logs, the hosts, the scan's log and shots (and the scans around it) and the facility's runbooks, then says what is wrong and what
to do. It often takes a minute or two, and the answer appears as it is
written. **Looked at ...** opens the list of what it looked at.

Answer it like a colleague: *the cable and the power are fine, what next?* It
cannot see lights or cables, so what you tell it helps most.

It can look at anything and change nothing: a restart or a setting it
recommends is yours to do. It can be wrong, so check what it says shows the
fault before you act on it. Anyone who opens the case sees the conversation.

Setting it up at a facility:
[GeecsTroubleshoot's README](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsTroubleshoot/README.md#a-new-facility).
