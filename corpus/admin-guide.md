# Workspace administration guide

This guide is for workspace owners and admins. It covers the settings that affect everyone in a workspace.

## Setting up single sign-on

Open Settings > Security > Single sign-on and paste the metadata URL from your identity provider. Acme Notes shows the values your identity provider needs in return: the entity ID and the assertion consumer service URL.

Test the connection with one account before you enforce it. Keep at least one owner able to sign in with a password until you are sure SSO works, so a misconfiguration cannot lock everyone out.

## Managing members

Admins can change a member's role or remove them from Settings > Members. When you remove someone, the notes they wrote stay in the workspace and keep their name as the author. Notebooks they owned are transferred to the admin who removed them.

To free a seat, remove the member. How removed seats affect your bill is described in the billing guide.

## Using the audit log

Admins can filter the audit log by person, action and date, and download the filtered results as a CSV file. Each entry shows who did what, when, and from which IP address.

## Workspace settings

The workspace name, icon and default notebook permissions are under Settings > General. Changing the default permissions only affects notebooks created afterwards; existing notebooks keep their settings.

## Deleting a workspace

Only the owner can delete a workspace. Type the workspace name to confirm. Members lose access immediately, and the data is removed on the schedule described in the data retention policy.
