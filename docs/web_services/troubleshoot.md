# Troubleshoot

When something is wrong and you do not know why, open Troubleshoot. You pick
from lists, checks run by themselves, and the result is posted to the
operations logbook for whoever looks at it next. It only reads: it changes no
device and restarts nothing.

## Report a problem

1. **What has the problem?** A device, an IOC or service, or the scanner.
2. **Which one?** Type a part of its name or its type to narrow the list. A
   device that is off on purpose shows the reason and cannot be reported.
3. **What is wrong with it?** Pick what you see. If none fits, pick
   **I'm not sure**: the same basic checks run either way.
4. For **Scan failed** and **Data missing**, pick the scan.
5. Check your name and press **Check it and post to the logbook**.

| Subject | You can pick |
|---|---|
| Device | Error or alarm · Frozen or not responding · Won't take a setting · Image looks wrong (cameras) · I'm not sure |
| IOC or service | Down or restarting · Running but not working · I'm not sure |
| Scanner | Scan failed · Won't start · Stuck · Data missing · I'm not sure |

## Read the result

The case's page fills in within seconds, at most half a minute. Each line is
one check:

- **ok**: checked, no fault there.
- **problem**: a fault, in the words of the service that reported it.
- **not checked**: the source did not answer or its answer was too old. It
  says nothing about the device.

A LabVIEW device gives little more than whether it is connected. **No fault
found** means these checks found none, not that nothing is wrong.

The post is in the operations logbook with the tag `#troubleshoot` and the
name of what you picked, so earlier cases of the same device are one tag
away. Edit it to fill in **What fixed it**: that line is what helps the next
person. If the logbook is down, the case waits and is posted when it returns; the
case's page says so.

Reporting the same problem again within half an hour opens the case that is
already there.

Setting it up at a facility:
[GeecsTroubleshoot's README](https://github.com/GEECS-BELLA/GEECS-Plugins/blob/master/GeecsTroubleshoot/README.md#a-new-facility).
